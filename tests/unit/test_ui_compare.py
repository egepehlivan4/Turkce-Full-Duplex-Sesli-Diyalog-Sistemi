"""Karşılaştırma API'si: compare_methods / evaluate çıktılarını değiştirmeden okur."""

import csv
import tempfile
import unittest
from pathlib import Path

from ui import compare
from ui.server import ApiError


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class TestCompare(unittest.TestCase):
    def test_comparison_and_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            base = {"session": "s1", "label": "backchannel", "asr_text": "Evet.", "Y1": "INTERRUPT", "Y2 öğrenilen": "INTERRUPT",
                    "Y2 sabit": "IGNORE", "Y4": "", "Y3": "IGNORE", "Y3_p": "0.02", "Y3_thr": "0.41", "Y5": "IGNORE",
                    "Y5_p": "nan", "Y5_thr": "0.42", "Y3 enerjisiz": "IGNORE"}
            write(d / "m__x_samples.csv", [{**base, "utt": "3", "window_ms": "300.0"},
                                           {**base, "utt": "3", "window_ms": "750.0", "Y4": "IGNORE"},
                                           {**base, "session": "s0", "utt": "1", "window_ms": "750.0", "label": "interruption"}])
            metric = {"variant": "", "subset": "", "method": "Y2 öğrenilen", "window_ms": "750.0", "n": "14",
                      "false_stop_x": "7", "false_stop_n": "7", "false_stop_lo": "0.6457", "false_stop_hi": "1.0",
                      "catch_x": "6", "catch_n": "7", "catch_lo": "0.4869", "catch_hi": "0.9743",
                      "other_stop_x": "0", "other_stop_n": "0", "other_stop_lo": "", "other_stop_hi": "",
                      "q_false_stop_x": "", "q_false_stop_n": "", "q_false_stop_lo": "", "q_false_stop_hi": "",
                      "auc": "0.21", "latency_median_ms": "720.0", "y2_thresholds_ms": "[416.0]"}
            write(d / "m__x.csv", [metric, {**metric, "method": "Y1", "y2_thresholds_ms": "", "auc": ""},
                                   {**metric, "method": "Y3 enerjisiz"}, {**metric, "variant": "no_energy"},
                                   {**metric, "subset": "no_answer"}])
            (d / "m__x.md").write_text("# Tek konuşmacı, yönergeli veri: yalnızca hat denemesi\n\n**yalnızca demo**\n\n"
                                       "Model: eğitim oturumları ['a', 'b'].\n\n| W | yöntem |\n", encoding="utf-8")
            (d / "yalniz_samples.csv").write_text("session\n", encoding="utf-8")  # ölçüm dosyası yok: listelenmez
            self.assertEqual(compare.list_comparisons(d), [{"id": "m__x", "bilgi": [
                "Tek konuşmacı, yönergeli veri: yalnızca hat denemesi", "yalnızca demo", "Model: eğitim oturumları a, b."]}])
            c = compare.comparison("m__x", d)
            self.assertEqual(c["yontemler"], ["Y1", "Y2 öğrenilen", "Y2 sabit", "Y3", "Y5", "Y4"])  # enerjisiz yok
            self.assertIn("yalnızca hat denemesi", c["uyari"])
            self.assertEqual([(o["oturum"], o["utt"]) for o in c["ornekler"]], [("s0", 1), ("s1", 3)])
            s1 = c["ornekler"][1]
            self.assertEqual(sorted(s1["pencereler"]), [300, 750])
            self.assertIsNone(s1["pencereler"][300]["kararlar"]["Y4"])
            self.assertEqual(s1["pencereler"][750]["kararlar"]["Y4"], "IGNORE")
            self.assertEqual(s1["pencereler"][300]["olasilik"], {"Y3": {"p": 0.02, "esik": 0.41}, "Y5": {"p": None, "esik": 0.42}})
            self.assertEqual([m["yontem"] for m in c["olcumler"]], ["Y1", "Y2 öğrenilen"])  # varyantlar ayrı, sıra sabit
            y2 = c["olcumler"][1]
            self.assertEqual(y2["false_stop"], {"x": 7, "n": 7, "lo": 0.6457, "hi": 1.0})
            self.assertIsNone(y2["other_stop"])  # n = 0
            self.assertIsNone(y2["q_false_stop"])  # eski çıktı: alan boş
            self.assertEqual((y2["esik_y2"], y2["auc"]), ("416", 0.21))
            for bad in ("../m__x", "a/b", ""):
                with self.assertRaises(ApiError):
                    compare.comparison(bad, d)
            with self.assertRaises(ApiError):
                compare.comparison("yalniz", d)
            write(d / "evaluation.csv", [{"strategy": "vad_only", "applied_window_ms": "750.0", "subset": "all",
                                          "n_labeled": "14", "n_truncated": "1", "false_stop_x": "7", "false_stop_n": "7",
                                          "false_stop_ci_low": "0.6457", "false_stop_ci_high": "1.0", "catch_x": "7",
                                          "catch_n": "7", "catch_ci_low": "0.6457", "catch_ci_high": "1.0",
                                          "other_stop_x": "0", "other_stop_n": "0", "other_stop_ci_low": "",
                                          "other_stop_ci_high": "", "latency_median_ms": "288.0"}])
            e = compare.evaluation(d / "evaluation.csv")
            self.assertEqual(e["satirlar"][0]["false_stop"], {"x": 7, "n": 7, "lo": 0.6457, "hi": 1.0})
            self.assertEqual((e["satirlar"][0]["kesilmis"], e["satirlar"][0]["pencere"]), (1, 750))
            self.assertEqual(compare.evaluation(d / "yok.csv")["satirlar"], [])


if __name__ == "__main__":
    unittest.main()
