"""tools/evaluate.py: Wilson aralığı, Cohen kappa, etiket birleştirme ve metrikler."""

import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import evaluate as ev  # noqa: E402

CFG = {"strategy": "duration", "applied_window_ms": "750.0", "lead_ms": "30.0", "asr_at_ms": "300/520",
       "min_duration_ms": "600.0", "asr_source": "log"}


def _row(utt, decision, latency, truncated=False, outcome="decision", phase="speak", session="s1", **cfg):
    row = dict(CFG, **cfg)
    row.update(session=session, live_utt=str(utt), phase=phase, outcome=outcome, decision=decision or "",
               decision_latency_ms=str(latency) if latency is not None else "", truncated=str(truncated))
    return row


class TestStats(unittest.TestCase):
    def test_wilson_known_values(self):
        lo, hi = ev.wilson(8, 10)
        self.assertAlmostEqual(lo, 0.4902, places=4)
        self.assertAlmostEqual(hi, 0.9433, places=4)
        lo, hi = ev.wilson(0, 5)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.4345, places=4)
        self.assertEqual(ev.wilson(0, 0), (None, None))

    def test_cohen_kappa_known_values(self):
        self.assertAlmostEqual(ev.cohen_kappa(list("yynn"), list("ynnn")), 0.5)
        self.assertEqual(ev.cohen_kappa(list("abc"), list("abc")), 1.0)
        self.assertAlmostEqual(ev.cohen_kappa(list("ab"), list("ba")), -1.0)
        self.assertIsNone(ev.cohen_kappa([], []))

    def test_percentile_nearest_rank(self):
        self.assertEqual(ev.percentile([10, 20, 30, 40], 50), 20)
        self.assertEqual(ev.percentile(list(range(1, 21)), 95), 19)
        self.assertIsNone(ev.percentile([], 50))


class TestLabels(unittest.TestCase):
    def test_consensus_and_single_labeler(self):
        labels = {("s1", 1): {"a": "backchannel", "b": "backchannel"}, ("s1", 2): {"a": "other", "b": "interruption"},
                  ("s1", 3): {"a": "interruption"}}
        resolved, disagreements = ev.resolve_labels(labels, None)
        self.assertEqual(resolved, {("s1", 1): "backchannel", ("s1", 3): "interruption"})
        self.assertEqual(disagreements, 1)
        resolved, _ = ev.resolve_labels(labels, "b")
        self.assertEqual(resolved, {("s1", 1): "backchannel", ("s1", 2): "interruption"})
        (a, b, n, k), = ev.kappas(labels)
        self.assertEqual((a, b, n), ("a", "b", 2))
        self.assertAlmostEqual(k, ev.cohen_kappa(["backchannel", "other"], ["backchannel", "interruption"]))


class TestEvaluate(unittest.TestCase):
    def test_rates_exclusions_and_truncated_split(self):
        labels = {("s1", 1): "backchannel", ("s1", 2): "backchannel", ("s1", 3): "interruption",
                  ("s1", 4): "interruption", ("s1", 5): "other", ("s1", 6): "unclear", ("s1", 7): "interruption"}
        rows = [
            _row(1, "INTERRUPT", 720),  # yanlış susma
            _row(2, "IGNORE", 720),
            _row(3, "INTERRUPT", 288, truncated=True),
            _row(4, "IGNORE", 720),
            _row(5, "INTERRUPT", 500),
            _row(6, "INTERRUPT", 720),  # belirsiz: hariç
            _row(7, None, None, outcome="assistant_finished"),  # kararsız
            _row(8, "INTERRUPT", 720),  # etiketsiz: hariç
            _row(1, "INTERRUPT", 0, phase="thinking"),  # SPEAK değil: hariç
        ]
        all_, no_trunc = ev.evaluate(rows, labels)
        self.assertEqual((all_["subset"], no_trunc["subset"]), ("all", "no_truncated"))
        self.assertEqual((all_["n_labeled"], all_["n_decided"], all_["n_undecided"], all_["n_truncated"]), (6, 5, 1, 1))
        self.assertEqual((all_["false_stop_x"], all_["false_stop_n"]), (1, 2))
        self.assertEqual((all_["catch_x"], all_["catch_n"]), (1, 2))
        self.assertEqual((all_["other_stop_x"], all_["other_stop_n"]), (1, 1))
        self.assertEqual((no_trunc["catch_x"], no_trunc["catch_n"]), (0, 1))
        self.assertEqual((all_["latency_n"], all_["latency_median_ms"], all_["latency_p95_ms"]), (5, 720.0, 720.0))
        self.assertEqual(ev.percentile([720, 720, 288, 720, 500], 50), 720)
        lo, hi = ev.wilson(1, 2)
        self.assertEqual((all_["false_stop_ci_low"], all_["false_stop_ci_high"]), (lo, hi))

    def test_labeled_without_replay_row_is_reported(self):
        labels = {("s1", 1): "backchannel", ("s1", 2): "interruption", ("s1", 3): "other", ("s2", 9): "other"}
        rows = [_row(1, "IGNORE", 720), _row(3, "INTERRUPT", 720, phase="listen")]
        all_, _ = ev.evaluate(rows, labels)
        # 2: hiç satır yok; 3: satır var ama SPEAK değil. s2 bu ayarda tekrar edilmedi: sayılmaz.
        self.assertEqual(all_["n_labels_missing"], 2)
        self.assertEqual(all_["labels_missing"], "s1:2;s1:3")

    def test_flagged_sessions_reported(self):
        labels = {("s1", 1): "backchannel", ("s2", 1): "backchannel"}
        rows = [_row(1, "IGNORE", 720, session_warnings="mic_overflow=3"),
                _row(1, "IGNORE", 720, session="s2", session_warnings="")]
        all_, _ = ev.evaluate(rows, labels)
        self.assertEqual(all_["flagged_sessions"], "s1(mic_overflow=3)")
        old_rows = [_row(1, "IGNORE", 720)]  # eski replay CSV'si: sütun yok
        self.assertEqual(ev.evaluate(old_rows, labels)[0]["flagged_sessions"], "")

    def test_live_latency_only_for_live_strategy_and_header(self):
        labels = {("s1", 1): "backchannel", ("s1", 2): "interruption"}
        rows = [
            _row(1, "IGNORE", 720, live_strategy="duration", live_decision_latency_ms="751.5"),
            _row(2, "INTERRUPT", 720, live_strategy="duration", live_decision_latency_ms="790.0"),
            _row(1, "INTERRUPT", 288, strategy="vad_only", live_strategy="duration", live_decision_latency_ms="751.5"),
        ]
        results = {(r["strategy"], r["subset"]): r for r in ev.evaluate(rows, labels)}
        dur = results[("duration", "all")]
        self.assertEqual((dur["live_latency_n"], dur["live_latency_median_ms"], dur["live_latency_p95_ms"]),
                         (2, 751.5, 790.0))
        self.assertEqual(results[("vad_only", "all")]["live_latency_n"], 0)  # canlı strateji başka
        with contextlib.redirect_stdout(io.StringIO()) as out:
            ev.print_table(list(results.values()))
        self.assertIn("kesim anı, ana döngü gecikmesi hariç", out.getvalue())
        self.assertIn("canlı decision_latency_ms", out.getvalue())

    def test_y2_threshold_unreachable_in_window(self):
        labels = {("s1", 1): "interruption"}
        def rows(window):
            r = _row(1, "IGNORE", window - 30, applied_window_ms=str(window))
            r.update(onset_ms="1000.0", start_ms="1288.0")
            return [r]
        by_w = {w: ev.evaluate(rows(w), labels)[0] for w in (300, 500, 750)}
        # duration, lead 30, eşik 600: W300 -> en fazla 288 (SPEECH_START), W500 -> 470, W750 -> 720
        self.assertEqual({w: r["y2_threshold_reachable"] for w, r in by_w.items()}, {300: False, 500: False, 750: True})
        self.assertEqual(by_w[500]["y2_max_voiced_ms"], 470.0)
        self.assertEqual(by_w[300]["y2_max_voiced_ms"], 288.0)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            ev.print_table(list(by_w.values()))
        self.assertIn("eşik ulaşılamaz", out.getvalue())
        other = _row(1, "INTERRUPT", 288, strategy="vad_only")
        self.assertIsNone(ev.evaluate([other], labels)[0]["y2_threshold_reachable"])

    def test_configs_are_separate(self):
        labels = {("s1", 1): "backchannel"}
        rows = [_row(1, "INTERRUPT", 288, strategy="vad_only"), _row(1, "IGNORE", 720)]
        results = ev.evaluate(rows, labels)
        by = {(r["strategy"], r["subset"]): r["false_stop_x"] for r in results}
        self.assertEqual(by[("vad_only", "all")], 1)
        self.assertEqual(by[("duration", "all")], 0)

    def test_main_writes_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "lab_a.csv").write_text(
                "session,utt,onset_ms,label,labeler\ns1,1,100,backchannel,a\ns1,3,900,interruption,a\n", encoding="utf-8"
            )
            (tmp / "lab_b.csv").write_text(
                "session,utt,onset_ms,label,labeler\ns1,1,100,backchannel,b\ns1,3,900,interruption,b\n", encoding="utf-8"
            )
            rows = [_row(1, "IGNORE", 720), _row(3, "INTERRUPT", 720)]
            with open(tmp / "rep.csv", "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                ev.main(["--labels", str(tmp / "lab_*.csv"), "--replay", str(tmp / "rep.csv"),
                         "--out", str(tmp / "eval" / "e.csv")])
            text = out.getvalue()
            self.assertIn("Cohen kappa a-b: 1.000 (n=2)", text)
            self.assertIn("1/1 %100", text)
            written = ev.read_csv(tmp / "eval" / "e.csv")
            self.assertEqual([r["subset"] for r in written], ["all", "no_truncated"])
            self.assertEqual((written[0]["catch_x"], written[0]["catch_n"]), ("1", "1"))
            self.assertTrue((tmp / "eval" / "e_kappa.csv").exists())


if __name__ == "__main__":
    unittest.main()
