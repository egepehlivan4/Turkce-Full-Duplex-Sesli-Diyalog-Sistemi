"""Veri hattı adımları: ayrı komutlar, yarıda kalırsa devam, exclusive OLMAYAN ayrıştırma,
örtüşme/duraksama adayları. Sahte arka uç (model indirme yok)."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _fakes  # noqa: F401
from data_pipeline import __main__ as cli
from data_pipeline import backends, steps, synthetic
from data_pipeline.candidates import find_candidates, merge_turns
from data_pipeline.common import read_json


def T(spk, a, b):
    return {"speaker": spk, "start": a, "end": b}


class TestCandidates(unittest.TestCase):
    def test_overlap_and_pause(self):
        turns = [T("A", 0.0, 3.0), T("B", 1.5, 1.9),  # örtüşme (A sürdürür)
                 T("A", 3.8, 6.0), T("B", 3.3, 3.6),   # A'nın 0,8 sn duraksamasında B
                 T("B", 8.0, 9.0)]                     # kimse konuşmuyor, duraksama da değil: aday değil
        c = find_candidates(turns)
        self.assertEqual([(x["kind"], x["onset_s"], x["main"]) for x in c], [("overlap", 1.5, "A"), ("pause", 3.3, "A")])
        self.assertAlmostEqual(c[0]["overlap_s"], 0.4)
        self.assertEqual(c[1]["main_resume_s"], 3.8)

    def test_requires_main_speaking_long_enough_and_merges_small_gaps(self):
        self.assertEqual(find_candidates([T("A", 0.0, 3.0), T("B", 0.5, 1.0)]), [])  # A ancak 0,5 sn konuşmuş
        merged = merge_turns([T("A", 0.0, 1.0), T("A", 1.1, 2.0), T("A", 2.5, 3.0)])
        self.assertEqual([(x["start"], x["end"]) for x in merged], [(0.0, 2.0), (2.5, 3.0)])

    def test_non_exclusive_overlap_is_kept(self):
        # exclusive çıktı örtüşmeyi silerdi: B'nin dönüşü A'nın içinde kalır
        c = find_candidates([T("A", 0.0, 4.0), T("B", 2.0, 2.5)])
        self.assertEqual(len(c), 1)
        self.assertEqual(c[0]["kind"], "overlap")


class TestPyannoteBackend(unittest.TestCase):
    def test_uses_non_exclusive_output_and_needs_token(self):
        class Seg:
            def __init__(self, a, b):
                self.start, self.end = a, b

        class Ann:
            def __init__(self, rows):
                self.rows = rows

            def itertracks(self, yield_label=False):
                return iter(self.rows)

        out = mock.Mock()
        out.speaker_diarization = Ann([(Seg(0, 3), "t", "A"), (Seg(1, 2), "t", "B")])  # örtüşme var
        out.exclusive_speaker_diarization = Ann([(Seg(0, 1), "t", "A")])
        d = backends.PyannoteDiarizer(model="x/y")
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "erişim anahtarı"):
                d.diarize(Path("a.wav"), Path("a.wav"))
        d._pipeline = lambda path: out  # model indirmeden
        turns = d.diarize(Path("a.wav"), Path("a.wav"))
        self.assertEqual([(t["speaker"], t["start"], t["end"]) for t in turns], [("A", 0.0, 3.0), ("B", 1.0, 2.0)])


class TestSteps(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        synthetic.write_dataset_dir(self.root, n_sources=2, n_events=6)

    def tearDown(self):
        self._tmp.cleanup()

    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = cli.main([*argv, "--data-dir", str(self.root)])
        return code, out.getvalue()

    def test_order_resume_and_force(self):
        code, out = self.run_cli("diarize", "--backend", "fake")
        self.assertEqual(code, 1)
        self.assertIn("önce 'prepare'", out)
        for step in ("prepare", "diarize", "candidates", "transcribe"):
            code, out = self.run_cli(step, "--backend", "fake")
            self.assertEqual(code, 0, out)
        code, out = self.run_cli("transcribe", "--backend", "fake")
        self.assertEqual(out.count("atlandı (hazır)"), 2)
        code, out = self.run_cli("candidates", "--force")
        self.assertNotIn("atlandı", out)
        d = read_json(self.root / "work" / "yapay_00" / "diarization.json")
        self.assertFalse(d["exclusive"])

    def test_interrupted_run_continues(self):
        self.run_cli("prepare")
        self.run_cli("diarize", "--backend", "fake")
        self.run_cli("candidates")
        calls = []
        real = steps.transcribe

        def flaky(root, src, backend, force=False, transcriber=None):
            calls.append(src.source_id)
            if src.source_id == "yapay_01":
                raise KeyboardInterrupt  # ikinci kaynakta yarıda kesildi
            return real(root, src, backend, force)

        with mock.patch.object(steps, "transcribe", flaky):
            with self.assertRaises(KeyboardInterrupt):
                self.run_cli("transcribe", "--backend", "fake")
        self.assertTrue((self.root / "work" / "yapay_00" / "transcript.json").exists())
        self.assertFalse((self.root / "work" / "yapay_01" / "transcript.json").exists())
        code, out = self.run_cli("transcribe", "--backend", "fake")
        self.assertIn("transcribe yapay_00: atlandı (hazır)", out)
        self.assertRegex(out, r"transcribe yapay_01: \d+ kelime")

    def test_changed_input_reprocessed_and_half_written_file_ignored(self):
        self.run_cli("prepare")
        self.run_cli("diarize", "--backend", "fake")
        p = self.root / "work" / "yapay_00" / "candidates.json"
        p.write_text('{"input": "eski", "candi', encoding="utf-8")  # yarım yazılmış
        code, out = self.run_cli("candidates")
        self.assertIn("candidates yapay_00: ", out)
        self.assertNotIn("yapay_00: atlandı", out)
        self.assertIn("candidates", read_json(p))

    def test_context_words_never_after_onset(self):
        for step in ("prepare", "diarize", "candidates", "transcribe"):
            self.run_cli(step, "--backend", "fake")
        tr = read_json(self.root / "work" / "yapay_00" / "transcript.json")
        cands = {str(c["cand_id"]): c for c in read_json(self.root / "work" / "yapay_00" / "candidates.json")["candidates"]}
        self.assertTrue(cands)
        for cid, v in tr["candidates"].items():
            self.assertTrue(all(w["end"] <= cands[cid]["onset_s"] + 1e-6 for w in v["context_words"]))


if __name__ == "__main__":
    unittest.main()
