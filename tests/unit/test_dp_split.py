"""Test kümesi seçimi: >=300, sınıf alt sınırları, kaynak başına <=%20, kaynak bazında bölme,
koşul sağlanmazsa eksik yazılır ve GEVŞETİLMEZ."""

import unittest

import _fakes  # noqa: F401
from data_pipeline import split


def make(sources: dict) -> list:
    """{kaynak: (bc, int, other)} -> örnekler."""
    out = []
    for sid, (bc, it, ot) in sources.items():
        labels = ["backchannel"] * bc + ["interruption"] * it + ["other"] * ot + ["unclear"] * 3
        out += [{"source": sid, "id": i + 1, "label": lab} for i, lab in enumerate(labels)]
    return out


class TestSplit(unittest.TestCase):
    def _check_invariants(self, p, samples):
        parts = p["assignment"]
        self.assertEqual(len(parts), len({s["source"] for s in samples}))  # her kaynak tek bölümde
        for sid, ids in p["test_samples"].items():
            self.assertEqual(parts[sid], "test")
        self.assertTrue(set(p["dropped_from_test_sources"]) <= {s for s, v in parts.items() if v == "test"})

    def test_feasible(self):
        srcs = {f"k{i:02d}": (60, 50, 25) for i in range(20)}  # 2700 örnek, 20 kaynak
        samples = make(srcs)
        p = split.plan(samples)
        self.assertTrue(p["ok"], p["deficits"])
        self.assertGreaterEqual(p["sizes"]["test"], 300)
        self.assertGreaterEqual(p["test_counts"]["backchannel"], 100)
        self.assertGreaterEqual(p["test_counts"]["interruption"], 100)
        self.assertGreaterEqual(p["test_counts"]["other"], 50)
        self.assertTrue(all(v <= 0.20 + 1e-9 for v in p["test_share"].values()))
        self.assertGreaterEqual(p["fractions"]["train"], 0.6)
        self.assertAlmostEqual(p["fractions"]["val"], 0.15, delta=0.06)
        self._check_invariants(p, samples)
        self.assertEqual(p, split.plan(samples))  # deterministik

    def test_one_big_source_capped_to_20_percent(self):
        srcs = {"dev": (400, 400, 200), **{f"k{i}": (25, 25, 12) for i in range(10)}}
        p = split.plan(make(srcs))
        self.assertTrue(all(v <= 0.20 + 1e-9 for v in p["test_share"].values()), p["test_share"])
        if "dev" in p["test_samples"]:
            self.assertIn("dev", p["dropped_from_test_sources"])  # fazlası hiçbir bölüme girmez

    def test_infeasible_reports_and_does_not_relax(self):
        p = split.plan(make({"a": (200, 200, 100), "b": (100, 100, 40), "c": (50, 50, 20)}))
        self.assertFalse(p["ok"])
        self.assertTrue(any("en az 5 kaynak" in d for d in p["deficits"]), p["deficits"])
        self.assertTrue(all(v <= 0.20 + 1e-9 for v in p["test_share"].values()) or p["deficits"])
        p2 = split.plan(make({f"k{i}": (10, 10, 2) for i in range(8)}))
        self.assertFalse(p2["ok"])
        self.assertTrue(any("other" in d and "eksik" in d for d in p2["deficits"]), p2["deficits"])
        self.assertTrue(any("örnek <" in d for d in p2["deficits"]))


if __name__ == "__main__":
    unittest.main()


class TestSplitCli(unittest.TestCase):
    def test_cli_reports_deficits_and_dataset_respects_parts(self):
        import contextlib
        import io
        import tempfile
        from pathlib import Path

        from data_pipeline import __main__ as cli
        from data_pipeline import dataset, steps, synthetic
        from data_pipeline.common import read_json
        from data_pipeline.sources import load_sources

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            synthetic.write_dataset_dir(root, n_sources=4, n_events=6)
            srcs, _ = load_sources(root)
            for s in srcs:
                steps.prepare(root, s)
                steps.diarize(root, s, "fake")
                steps.candidates(root, s)
                steps.transcribe(root, s, "fake")
                steps.autolabel(root, s)
                steps.features(root, s, "fake")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = cli.main(["split", "--name", "b1", "--data-dir", tmp])
            self.assertEqual(code, 1)  # yapay veri az: koşullar sağlanmaz, gevşetilmez
            self.assertIn("KOŞULLAR SAĞLANMADI", out.getvalue())
            plan = read_json(root / "splits" / "b1.json")
            with self.assertRaises(SystemExit):
                cli.main(["dataset", "--name", "t", "--split", "b1", "--part", "test", "--data-dir", tmp])
            # yapay veri azken her kaynak teste gidebilir; elle bir kaynağı eğitime al (bölüm filtresini sınamak için)
            from data_pipeline.common import write_json
            sid = sorted(plan["assignment"])[0]
            plan["assignment"][sid] = "train"
            write_json(root / "splits" / "b1.json", plan)
            with contextlib.redirect_stdout(io.StringIO()):
                cli.main(["dataset", "--name", "tr", "--split", "b1", "--part", "train", "--data-dir", tmp])
            import sys
            sys.path.insert(0, str(_fakes.REPO_ROOT / "tools"))
            import train_classifier as tc
            got = {s["session"] for s in tc.read_dataset(root / "datasets" / "tr" / "dataset.csv")}
            self.assertEqual(got, {k for k, v in plan["assignment"].items() if v == "train"})
