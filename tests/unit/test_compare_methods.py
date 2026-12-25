"""tools/compare_methods.py: LightGBM'siz kısımlar (yapay örnek + elle
yazılmış LOSO tahminleri). Modeli yükleyen uçtan uca test: lgb_cases.TestCompare."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compare_methods as cm  # noqa: E402
from _synthetic import synthetic_samples  # noqa: E402


def _oof(samples, decide):
    rows = []
    for s in samples:
        for name in ("y3", "y5"):
            d = decide(name, s)
            rows.append({"set": name, "session": s["session"], "utt": str(s["utt"]), "window_ms": str(s["window_ms"]),
                         "label": s["label"], "decision": d, "pred_class": "interruption" if d == "INTERRUPT" else "backchannel",
                         "predict_ms": "0.5", "p_interruption": "0.9" if d == "INTERRUPT" else "0.1"})
    return rows


class TestMcNemar(unittest.TestCase):
    def test_exact_values(self):
        self.assertAlmostEqual(cm.mcnemar_exact(0, 5), 0.0625)
        self.assertAlmostEqual(cm.mcnemar_exact(1, 9), 2 * 11 / 1024)
        self.assertEqual(cm.mcnemar_exact(3, 3), 1.0)
        self.assertEqual(cm.mcnemar_exact(0, 0), 1.0)


class TestY2(unittest.TestCase):
    def test_threshold_uses_only_other_sessions(self):
        samples = [s for s in synthetic_samples(n_sessions=3, per_class=6) if s["window_ms"] == 750.0]
        a = cm.y2_decisions(samples, 0.85)
        changed = [dict(s, voiced_ms=s["voiced_ms"] * 0.1) if s["session"] == "s0" else s for s in samples]
        b = cm.y2_decisions(changed, 0.85)
        thr = lambda d, sess: {v[1] for k, v in d.items() if k[0] == sess}  # noqa: E731
        self.assertEqual(thr(a, "s0"), thr(b, "s0"))  # s0'ın kendi verisi eşiğini etkilemez
        self.assertNotEqual(thr(a, "s1"), thr(b, "s1"))
        self.assertEqual({v[2] for v in a.values()}, {"loso"})


class TestCompare(unittest.TestCase):
    def test_same_samples_metrics_and_mcnemar(self):
        samples = synthetic_samples(n_sessions=3, per_class=4)
        # Y3 bütün geri bildirimlerde susturur, Y5 hiçbirinde; söz kesmeler ikisinde de yakalanır
        oof = _oof(samples, lambda name, s: "INTERRUPT" if s["label"] == "interruption" or (name == "y3" and s["label"] == "backchannel") else "IGNORE")
        oof = [r for r in oof if not (r["utt"] == "1" and r["set"] == "y5")]  # bir örnekte Y5 yok -> o örnek hepsinden çıkar
        rows, tests = cm.compare(samples, oof, 0.85)
        self.assertEqual({(r["method"], r["window_ms"]) for r in rows}, {(m, w) for m in cm.METHODS for w in (300.0, 500.0, 750.0)})
        by = {(r["method"], r["window_ms"]): r for r in rows}
        self.assertEqual({r["n"] for r in rows if r["window_ms"] == 300.0}, {35})  # aynı örnekler
        self.assertEqual(by[("Y2 sabit", 300.0)]["catch_x"], 0)  # 600 ms, W300'de ulaşılamaz
        self.assertEqual(by[("Y2 sabit", 750.0)]["y2_thresholds_ms"], [600.0])
        q = [s for s in samples if s["window_ms"] == 300.0 and s["label"] == "backchannel" and s["utt"] != 1
             and cm.question_context(s)]
        self.assertEqual((by[("Y3", 300.0)]["q_false_stop_x"], by[("Y3", 300.0)]["q_false_stop_n"]), (len(q), len(q)))
        self.assertEqual(by[("Y5", 300.0)]["q_false_stop_x"], 0)
        self.assertEqual((by[("Y1", 300.0)]["false_stop_x"], by[("Y1", 300.0)]["false_stop_n"]), (11, 11))
        self.assertEqual(by[("Y3", 300.0)]["false_stop_x"], 11)
        self.assertEqual(by[("Y5", 300.0)]["false_stop_x"], 0)
        self.assertEqual(by[("Y5", 300.0)]["macro_f1"], 1.0)
        self.assertIsNone(by[("Y1", 300.0)]["macro_f1_3class"])
        self.assertEqual(by[("Y1", 750.0)]["latency_median_ms"], 280.0)  # SPEECH_START - onset
        self.assertGreater(by[("Y5", 750.0)]["latency_median_ms"], 720.0)  # kesim + özellik + tahmin
        t = next(t for t in tests if t["window_ms"] == 300.0)
        self.assertEqual((t["y3_only_stop"], t["y5_only_stop"]), (11, 0))
        self.assertAlmostEqual(t["p"], cm.mcnemar_exact(11, 0))
        meta = {"data": {"n_utterances": 36, "sessions": {"s0": 12}, "labels": {}, "cue_types": {}}, "target_catch": 0.85,
                "warnings": ["yalnızca 36 örnek (< 100)"], "models": {}}
        report = cm.render(meta, [("full", "all", rows, tests)])
        self.assertTrue(report.startswith("# " + cm.HEADER))
        self.assertIn("**UYARI:** yalnızca 36 örnek", report)
        self.assertIn("Soru bağlamındaki geri bildirimlerde yanlış susma", report)
        self.assertIn("Y2 sabit (eşik 600 ms)", report)
        # eşikten bağımsız ayırma gücü: Y3 geri bildirimlerde de 0.9 verir, Y5 yalnızca söz kesmelerde
        self.assertEqual(by[("Y5", 300.0)]["auc"], 1.0)
        self.assertLess(by[("Y3", 300.0)]["auc"], 1.0)
        self.assertEqual(by[("Y5", 300.0)]["auc_pos"] + by[("Y5", 300.0)]["auc_neg"], 35)
        self.assertIn("ROC-AUC", report)
        self.assertIn("| 300 | Y5 (P(interruption)) | 1.00 |", report)
        self.assertIn("Y2 (voiced_ms)", report)

    def test_no_answer_subset_and_variant_select_rows(self):
        samples = synthetic_samples(n_sessions=3, per_class=4)
        oof = []
        for variant in ("full", "no_energy"):
            for subset, keep in (("all", lambda s: True), ("no_answer", lambda s: s["cue_type"] != "answer")):
                part = [s for s in samples if keep(s)]
                oof += [dict(r, variant=variant, subset=subset)
                        for r in _oof(part, lambda name, s: "INTERRUPT" if variant == "full" else "IGNORE")]
        rows, _ = cm.compare(samples, oof, 0.85, "no_energy", "no_answer")
        answer = sum(s["cue_type"] == "answer" for s in samples if s["window_ms"] == 300.0)
        self.assertGreater(answer, 0)
        self.assertEqual({r["n"] for r in rows if r["window_ms"] == 300.0}, {36 - answer})
        self.assertEqual({r["catch_x"] for r in rows if r["method"] in ("Y3", "Y5")}, {0})  # no_energy tahminleri
        self.assertEqual({(r["variant"], r["subset"]) for r in rows}, {("no_energy", "no_answer")})


class TestRocAuc(unittest.TestCase):
    def test_values(self):
        self.assertEqual(cm.roc_auc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]), (1.0, 2, 2))
        self.assertEqual(cm.roc_auc([0.1, 0.2, 0.9, 0.8], [1, 1, 0, 0]), (0.0, 2, 2))
        self.assertEqual(cm.roc_auc([0.5, 0.5, 0.5], [1, 0, 0]), (0.5, 1, 2))  # eşitlik 1/2
        self.assertEqual(cm.roc_auc([0.7, 0.3, 0.5], [1, 0, 1]), (1.0, 2, 1))
        self.assertAlmostEqual(cm.roc_auc([3, 1, 2, 4], [1, 0, 1, 0])[0], 0.5)
        self.assertEqual(cm.roc_auc([0.4, float("nan"), 0.2], [1, 1, 0]), (1.0, 1, 1))  # NaN dışarıda
        self.assertEqual(cm.roc_auc([0.4, 0.6], [1, 1]), (None, 2, 0))  # tek sınıf: tanımsız


if __name__ == "__main__":
    unittest.main()
