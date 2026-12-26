"""Doğal veride kestirme denetimi: rapora yazılır; konum özellikleri açık (varsayılan) ya da dışarıda."""

import sys
import tempfile
import unittest
from pathlib import Path

import _fakes  # noqa: F401
from data_pipeline import dataset, steps, synthetic
from data_pipeline.common import read_json, write_json
from data_pipeline.sources import load_sources

sys.path.insert(0, str(_fakes.REPO_ROOT / "tools"))
import train_classifier as tc  # noqa: E402


class TestDatasetAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        synthetic.write_dataset_dir(cls.root, n_sources=2, n_events=12)
        cls.sources, _ = load_sources(cls.root)
        for s in cls.sources:
            steps.prepare(cls.root, s)
            steps.diarize(cls.root, s, "fake")
            steps.candidates(cls.root, s)
            steps.transcribe(cls.root, s, "fake")
            steps.autolabel(cls.root, s)
            steps.features(cls.root, s, "fake")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _plant_position_shortcut(self):
        """Etiketleri ctx_ms_since_sentence_start'a göre yeniden yaz: konum sınıfı tek başına ele verir."""
        for s in self.sources:
            p = steps.paths(self.root, s.source_id)
            rows = {r["utt"]: r for r in read_json(p["features"])["rows"] if r["window_ms"] == 750.0}
            lab = read_json(p["labels"])
            for r in lab["labels"]:
                ms = rows[r["cand_id"]]["ctx_ms_since_sentence_start"]
                if ms is not None:
                    r["label"] = "interruption" if ms > 1500 else "backchannel"
            write_json(p["labels"], lab)

    def test_natural_audit_written_with_position_on(self):
        self._plant_position_shortcut()
        r = dataset.build(self.root, self.sources, "d1")
        md = (r["dir"] / "audit.md").read_text(encoding="utf-8")
        self.assertIn("doğal veride AÇIK", md)
        self.assertIn("OLASI KESTİRME", md)
        self.assertTrue(any("ctx_ms_since_sentence_start" in w and "modelde yok" not in w for w in r["warnings"]))
        audit = read_json(r["dir"] / "audit.json")
        self.assertTrue(audit["audit"]["750.0"]["ctx_ms_since_sentence_start"]["in_model"])
        build = read_json(r["dir"] / "build.json")
        self.assertEqual(build["settings"]["exclude_features"], [])
        samples = tc.read_dataset(r["dir"] / "dataset.csv")  # train_classifier okur
        self.assertEqual(len(samples), r["n"])
        self.assertEqual({s["cue_type"] for s in samples}, {""})
        self.assertEqual(tc.resolve_exclude(["auto"], samples), ())  # doğal veri: auto konumu açık bırakır

        r2 = dataset.build(self.root, self.sources, "d2", exclude=("position",))
        md2 = (r2["dir"] / "audit.md").read_text(encoding="utf-8")
        self.assertIn("modelden ÇIKARILDI", md2)
        self.assertTrue(all("modelde yok" in w for w in r2["warnings"] if "ctx_ms_since" in w or "ctx_spoken" in w))

    def test_suspicious_weight_and_unclear_excluded(self):
        r = dataset.build(self.root, self.sources, "d3")
        samples = tc.read_dataset(r["dir"] / "dataset.csv")
        labels = {}
        for s in self.sources:
            for x in read_json(steps.paths(self.root, s.source_id)["labels"])["labels"]:
                labels[(s.source_id, x["cand_id"])] = x
        for smp in samples:
            x = labels[(smp["session"], smp["utt"])]
            self.assertNotEqual(x["label"], "unclear")
            self.assertEqual(smp["weight"], tc.SUSPICIOUS_WEIGHT if x["suspicious"] else 1.0)


if __name__ == "__main__":
    unittest.main()
