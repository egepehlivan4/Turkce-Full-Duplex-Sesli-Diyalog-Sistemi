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
        # her dış kat: 2 eğitim oturumu (< 3) -> eşik için 5 katlı iç CV (5 model) + 1 dış model
        self.assertEqual(len(calls), 3 * 6)
        self.assertEqual(len(rows), len(samples))
        self.assertEqual({r["threshold_source"] for r in rows}, {"stratified_5fold"})

    def test_oof_probs_never_score_seen_rows(self):
        samples = [s for s in synthetic_samples(n_sessions=4, per_class=4) if s["window_ms"] == 500.0]
        names = ft.FEATURE_SETS["y3"]
        X, y = tc._xy(samples, names)
        col = list(names).index("cut_ms")
        for groups, source in ((np.array([s["session"] for s in samples]), "session_cv"),
                               (np.array(["tek"] * len(samples)), "stratified_5fold")):
            seen, real_fit = [], tc.fit

            def spy(Xf, yf, names_, seed, rounds=tc.NUM_ROUNDS):
                model = real_fit(Xf, yf, names_, seed, rounds)
                ids = {round(v, 6) for v in Xf[:, col]}

                class Guard:  # tahmin edilen satır bu modelin eğitiminde olmamalı
                    def predict(self, Xp):
                        assert not ids & {round(v, 6) for v in Xp[:, col]}, "eğitim satırı tahmin edildi"
                        return model.predict(Xp)

                seen.append(len(yf))
                return Guard()

            tc.fit = spy
            try:
                probs, got = tc.oof_probs(X, y, groups, names, seed=0, rounds=10)
            finally:
                tc.fit = real_fit
            self.assertEqual(got, source)
            self.assertEqual(len(seen), 4 if source == "session_cv" else 5)
            np.testing.assert_allclose(probs.sum(axis=1), 1.0)

    def test_final_threshold_is_out_of_fold_not_in_sample(self):
        samples = [s for s in synthetic_samples(n_sessions=1, per_class=8, seed=3) if s["window_ms"] == 750.0]
        names = ft.FEATURE_SETS["y5"]
        X, y = tc._xy(samples, names)
        with tempfile.TemporaryDirectory() as tmp:
            meta, _ = _quiet(tc.train, samples, Counter(), Path(tmp), seed=0, rounds=30)
        info = meta["models"]["y5_full_all_w750"]
        self.assertEqual(info["threshold_source"], "stratified_5fold")
        probs, _ = tc.oof_probs(X, y, np.array(["s0"] * len(y)), names, seed=0, rounds=30)
        expected, _ = tc.choose_threshold(probs[:, tc.INTERRUPTION], y, 0.85)
        self.assertAlmostEqual(info["threshold"], round(expected, 6))
        in_sample, _ = tc.choose_threshold(tc.fit(X, y, names, 0, 30).predict(X)[:, tc.INTERRUPTION], y, 0.85)
        self.assertNotAlmostEqual(info["threshold"], round(in_sample, 6), places=4)


class TestSampleWeight(unittest.TestCase):
    def test_suspicious_rows_weigh_less(self):
        """Şüpheli (düşük ağırlıklı) örneklerin etiketi ters olsa da model onlardan az etkilenir."""
        rng = np.random.default_rng(0)
        x = rng.normal(size=(120, 1))
        y = (x[:, 0] > 0).astype(np.int64)  # 0 = backchannel, 1 = interruption
        flip = rng.random(120) < 0.35  # şüpheli ve ters etiketli
        y_noisy = np.where(flip, 1 - y, y)
        sw_low = np.where(flip, 0.05, 1.0)
        acc = {}
        for name, w in (("esit", None), ("dusuk", sw_low)):
            m = tc.fit(x, y_noisy, ["f"], 0, 40, w)
            acc[name] = float(np.mean(np.argmax(m.predict(x), axis=1) == y))
        self.assertGreater(acc["dusuk"], acc["esit"])
        rows = [dict(s, weight=0.5) for s in synthetic_samples()[:3]]
        with tempfile.TemporaryDirectory() as tmp:
            tc.write_rows(Path(tmp) / "d.csv", rows, tc.DATASET_META + list(ft.FEATURE_SETS["y5"]))
            self.assertEqual({r["weight"] for r in tc.read_dataset(Path(tmp) / "d.csv")}, {0.5})


class TestExcludeTraining(unittest.TestCase):
    def test_excluded_groups_absent_from_every_model(self):
        samples = synthetic_samples()
        with tempfile.TemporaryDirectory() as tmp:
            meta, _ = _quiet(tc.train, samples, Counter(), Path(tmp), seed=0, rounds=10,
                             variants=("full", "no_energy", "no_position"), exclude=("position",))
            self.assertEqual(meta["variants"], ["full", "no_energy"])  # no_position zaten çıkarılmış
            self.assertEqual(meta["excluded_features"], list(ft.DROP_GROUPS["position"]))
            for info in meta["models"].values():
                self.assertFalse(set(info["features"]) & set(ft.DROP_GROUPS["position"]), info)
            from modules.tree_model import load_model_dir

            _, models = load_model_dir(Path(tmp), "y5")  # meta kontrolü dışlamayı tanır
            self.assertNotIn("ctx_spoken_words", models[750.0][2])


class TestTrainAndLoad(unittest.TestCase):
    def test_train_save_load_deterministic(self):
        samples = synthetic_samples()
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            meta, out = _quiet(tc.train, samples, Counter(), a, seed=0, rounds=30)
            self.assertIn("shortcut_audit", meta)  # kestirme denetimi meta.json'da
            self.assertIn("shortcut_warnings", json.loads((a / "meta.json").read_text(encoding="utf-8")))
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


class TestTreeModelParity(unittest.TestCase):
    """modules/tree_model.py (lightgbm'siz) ile LightGBM aynı olasılığı verir."""

    def _data(self, rng, n, d=6):
        X = rng.normal(size=(n, d))
        X[rng.random(X.shape) < 0.15] = np.nan
        X[rng.random(X.shape) < 0.1] = 0.0
        X[rng.random(X.shape) < 0.03] = 1e-40  # LightGBM bunu 0 sayar
        X[:, 0] = np.round(X[:, 0], 1)  # tekrar eden değerler -> eşiğe tam eşit girdiler
        return X

    def test_parity_with_nan_branches(self):
        import lightgbm as lgb
        from modules.tree_model import TreeModel, export_booster

        rng = np.random.default_rng(42)
        for extra in ({}, {"zero_as_missing": True}, {"use_missing": False}, {"num_leaves": 15, "max_depth": -1}):
            with self.subTest(params=extra):
                X = self._data(rng, 600)
                y = (np.nan_to_num(X[:, 1]) + np.isnan(X[:, 2]) + rng.normal(size=600) > 0.5).astype(int)
                y[np.nan_to_num(X[:, 3]) > 1.0] = 2
                params = {"objective": "multiclass", "num_class": 3, "verbose": -1, "num_leaves": 7,
                          "min_data_in_leaf": 5, "seed": 0, "deterministic": True, "num_threads": 1, **extra}
                booster = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=60)
                model = TreeModel(json.loads(json.dumps(export_booster(booster))))  # JSON gidiş-dönüş
                test = self._data(rng, 1200)
                # bölme eşiklerinin tam kendisi ve hemen yanı (dışa aktarılan, tam hassas eşikler)
                thresholds = list(zip(model.feature, model.threshold))
                edge = np.repeat(test[:1], 3 * len(thresholds), axis=0)
                for i, (f, thr) in enumerate(thresholds):
                    edge[3 * i : 3 * i + 3, f] = [thr, np.nextafter(thr, -np.inf), np.nextafter(thr, np.inf)]
                test = np.vstack([test, edge])
                self.assertGreaterEqual(len(test), 1000)
                diff = np.abs(model.predict_proba(test) - booster.predict(test)).max()
                self.assertLessEqual(diff, 1e-9, extra)
                print(f"\n  tree_model parity {extra or 'varsayılan'}: {len(test)} satır, en büyük fark {diff:.2e}",
                      file=sys.stderr)
                if extra.get("zero_as_missing"):
                    self.assertTrue((model.missing == 1).any())  # missing_type Zero
                if extra.get("use_missing") is False:
                    self.assertTrue((model.missing == 0).all())  # missing_type None

    def test_exported_training_models_match(self):
        from modules.tree_model import load_model_dir

        samples = synthetic_samples(n_sessions=3, per_class=6)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "m"
            _quiet(tc.train, samples, Counter(), out, seed=0, rounds=40, variants=("full", "no_energy"))
            _, boosters = tc.load_models(out)
            for name in tc.SETS:
                for variant in ("full", "no_energy"):
                    _, models = load_model_dir(out, name, variant)
                    for w, (model, thr, names) in models.items():
                        X = np.array([[x[n] for n in names] for x in samples if x["window_ms"] == w])
                        ref = boosters[tc.model_key(name, variant, "all", w)].predict(X)
                        self.assertLessEqual(np.abs(model.predict_proba(X) - ref).max(), 1e-9)


if __name__ == "__main__":
    unittest.main()
