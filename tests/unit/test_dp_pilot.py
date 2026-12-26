"""Pilot: temiz (ayrı kanal) ve karışık kanalın aday bulma, özellik, etiket ve saat karşılaştırması."""

import tempfile
import unittest
from pathlib import Path

import _fakes  # noqa: F401
from data_pipeline import pilot, steps, synthetic
from data_pipeline.sources import load_sources


def T(spk, a, b):
    return {"speaker": spk, "start": a, "end": b}


class TestPieces(unittest.TestCase):
    def test_vad_turns(self):
        probs = [(32.0 * i, 1.0 if 10 <= i < 30 or 34 <= i < 50 else 0.0) for i in range(1, 80)]
        turns = pilot.vad_turns(probs, "CH0", threshold=0.5)
        self.assertEqual(len(turns), 1)  # 4 pencerelik (128 ms) boşluk yutulur
        self.assertAlmostEqual(turns[0]["start"], 0.288, places=3)

    def test_mapping_and_match(self):
        mixed = [T("S1", 0, 5), T("S2", 2, 2.5)]
        clean = [T("CH0", 0, 5), T("CH1", 2.05, 2.5)]
        m = pilot.speaker_map(mixed, clean)
        self.assertEqual(m, {"S1": "CH0", "S2": "CH1"})
        mc = [{"onset_s": 2.0, "listener": "S2"}, {"onset_s": 9.0, "listener": "S2"}]
        cc = [{"onset_s": 2.05, "listener": "CH1"}, {"onset_s": 2.1, "listener": "CH0"}]
        pairs = pilot.match(mc, cc, m)
        self.assertEqual([(a["onset_s"], b["onset_s"]) for a, b in pairs], [(2.0, 2.05)])


class TestRun(unittest.TestCase):
    def test_report_on_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            synthetic.write_dataset_dir(root, n_sources=2, n_events=12)
            srcs, _ = load_sources(root)
            for s in srcs:
                steps.prepare(root, s)
                steps.diarize(root, s, "fake")
                steps.candidates(root, s)
                steps.transcribe(root, s, "fake")
                steps.autolabel(root, s)
                steps.features(root, s, "fake")
            r = pilot.run(root, srcs, "fake")
            self.assertGreater(r["n_matched"], 0)
            self.assertLessEqual(r["precision"], 1.0)
            self.assertLess(r["recall"], 1.0)  # sahte ayrıştırma kimi kısa dönüşleri kaçırıyor
            self.assertEqual(r["label_agreement"]["n"], r["n_matched"])
            self.assertIn("energy_max_db", {x["feature"] for x in r["feature_diff_w750"]})
            self.assertGreater(r["estimate"]["processing_hours"], 0)
            md = (root / "pilot" / "pilot.md").read_text(encoding="utf-8")
            self.assertIn("YAPAY SES", md)
            self.assertIn("VARSAYIM", md)

    def test_no_channels_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = synthetic.write_dataset_dir(root, n_sources=1, n_events=6)
            import csv
            from data_pipeline.sources import FIELDS
            rows[0]["channels"] = ""
            with open(root / "sources.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            (s,), _ = load_sources(root)
            steps.prepare(root, s)
            with self.assertRaisesRegex(RuntimeError, "ayrı kanallı kaynak yok"):
                pilot.run(root, [s], "fake")


if __name__ == "__main__":
    unittest.main()
