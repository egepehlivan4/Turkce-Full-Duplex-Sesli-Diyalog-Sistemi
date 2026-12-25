"""LightGBM gerektiren testler. torch'suz ayrı bir süreçte çalışır
(test_train_classifier.TestLightGBMCases başlatır): torch ve LightGBM aynı
süreçte farklı OpenMP kopyaları yükler (macOS'ta süreç çöker). Doğrudan:
    python -m unittest lgb_cases      (tests/unit içinde)
"""

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_classifier as tc  # noqa: E402
from _synthetic import synthetic_samples  # noqa: E402
from modules import features as ft  # noqa: E402

assert "torch" not in sys.modules, "lgb_cases torch'suz süreçte çalışmalı"


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        result = fn(*a, **k)
    return result, out.getvalue()


class TestLoso(unittest.TestCase):
    def test_held_out_session_never_in_training(self):
        samples = [s for s in synthetic_samples(n_sessions=3, per_class=5) if s["window_ms"] == 500.0]
        names = ft.FEATURE_SETS["y3"]
        id_to_session = {round(s["cut_ms"], 6): s["session"] for s in samples}
        calls, real_fit = [], tc.fit

        def spy(X, y, names_, seed, rounds=tc.NUM_ROUNDS):
            col = list(names_).index("cut_ms")
            calls.append({id_to_session[round(v, 6)] for v in X[:, col]})
            return real_fit(X, y, names_, seed, rounds)

        tc.fit = spy
        try:
            rows = tc.loso(samples, names, seed=0, target=0.85, rounds=20)
        finally:
            tc.fit = real_fit
        everyone = {"s0", "s1", "s2"}
        self.assertTrue(all(c < everyone for c in calls))  # hiçbir model test oturumunu görmüyor
        # her dış kat: 2 iç model (2 oturum dışarıda) + 1 dış model (yalnızca test dışarıda)
        self.assertEqual(sorted(len(everyone - c) for c in calls), [1] * 3 + [2] * 6)
        self.assertEqual(len(rows), len(samples))
        self.assertEqual({r["threshold_source"] for r in rows}, {"loso"})

    def test_two_sessions_use_in_sample_inner_threshold(self):
        samples = [s for s in synthetic_samples(n_sessions=2, per_class=4) if s["window_ms"] == 300.0]
        rows = tc.loso(samples, ft.FEATURE_SETS["y5"], seed=0, target=0.85, rounds=10)
        self.assertEqual({r["threshold_source"] for r in rows}, {"in_sample"})


class TestTrainAndLoad(unittest.TestCase):
    def test_train_save_load_deterministic(self):
        samples = synthetic_samples()
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            meta, out = _quiet(tc.train, samples, Counter(), a, seed=0, rounds=30)
            _quiet(tc.train, samples, Counter(), b, seed=0, rounds=30)
            self.assertIn("UYARI: SONUÇLAR GÜVENİLİR DEĞİL", out)  # 96 konuşma < 100
            self.assertEqual(len(meta["models"]), 12)  # 2 küme x 2 alt küme x 3 pencere
            self.assertEqual(meta["data"]["n_utterances"], 96)
            self.assertTrue(any("< 100" in w for w in meta["warnings"]))
            def without_timing(path):
                with open(path, encoding="utf-8") as f:
                    return [{k: v for k, v in r.items() if k != "predict_ms"} for r in csv.DictReader(f)]

            self.assertEqual(without_timing(a / "oof.csv"), without_timing(b / "oof.csv"))  # sabit seed
            with open(a / "oof.csv", encoding="utf-8") as f:
                oof = list(csv.DictReader(f))
            no_answer = [x for x in samples if x["cue_type"] != "answer"]
            self.assertEqual(len(oof), 2 * (len(samples) + len(no_answer)))
            self.assertEqual({r["subset"] for r in oof}, {"all", "no_answer"})
            inter = [r for r in oof if r["label"] == "interruption" and r["set"] == "y3" and r["window_ms"] == "750.0"
                     and r["subset"] == "all"]
            self.assertGreaterEqual(sum(r["decision"] == "INTERRUPT" for r in inter) / len(inter), 0.7)
            loaded_meta, models = tc.load_models(a)
            self.assertEqual(set(models), {tc.model_key(s, "full", sub, w) for s in tc.SETS
                                           for sub in tc.SUBSETS for w in (300.0, 500.0, 750.0)})
            x = np.array([[samples[0][n] for n in ft.FEATURE_SETS["y5"]]])
            self.assertEqual(models["y5_full_all_w300"].predict(x).shape, (1, 3))
            self.assertEqual(len(tc.read_dataset(a / "dataset.csv")), len(samples))

            meta_path = a / "meta.json"
            original = meta_path.read_text(encoding="utf-8")
            for change, message in (
                (lambda m: m.update(feature_signature="0" * 16), "features.py değişmiş"),
                (lambda m: m["feature_sets"]["y5"].pop(), "y5 özellik listesi farklı"),
                (lambda m: m.update(feature_version="0"), "feature_version"),
            ):
                m = json.loads(original)
                change(m)
                meta_path.write_text(json.dumps(m), encoding="utf-8")
                with self.assertRaises(tc.ModelMismatchError) as ctx:
                    tc.load_models(a)
                self.assertIn(message, str(ctx.exception))
            meta_path.write_text(original, encoding="utf-8")


class TestCompare(unittest.TestCase):
    """compare_methods: LightGBM modelleri yükleyen kısım (önem sırası)."""

    def test_compare_report(self):
        import compare_methods as cm

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "m"
            _quiet(tc.train, synthetic_samples(), Counter(), model_dir, seed=0, rounds=30,
                   variants=("full", "no_energy"))
            result, out = _quiet(cm.main, [str(model_dir), "--out", str(Path(tmp) / "cmp")])
            self.assertIn("Tek konuşmacı, yönergeli veri: yalnızca hat denemesi", out)
            report = (Path(tmp) / "cmp" / "m.md").read_text(encoding="utf-8")
            self.assertTrue(report.startswith("# Tek konuşmacı, yönergeli veri: yalnızca hat denemesi"))
            self.assertIn("voiced_ms", report)  # en önemli özellikler
            methods = {(r["method"], r["window_ms"], r["variant"], r["subset"]) for r in result["rows"]}
            self.assertEqual(methods, {(m, w, v, sub) for m in cm.METHODS for w in (300.0, 500.0, 750.0)
                                       for v in ("full", "no_energy") for sub in ("all", "no_answer")})
            self.assertIn("SORUYU CEVAPLA hariç", report)
            self.assertIn("energy özellikleri olmadan", report)
            meta, _ = tc.load_models(model_dir)
            for info in meta["models"].values():
                if info["variant"] == "no_energy":
                    self.assertFalse(any(f.startswith("energy_") for f in info["features"]))


if __name__ == "__main__":
    unittest.main()
