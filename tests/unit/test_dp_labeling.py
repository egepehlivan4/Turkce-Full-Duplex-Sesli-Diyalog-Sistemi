"""Elle etiketleme mevcut araçla (label_session.label_loop), otomatik etiket gizli;
iki etiketleyicide >= 100 ortak örnek ve Cohen kappa."""

import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _fakes  # noqa: F401
from data_pipeline import __main__ as cli
from data_pipeline import labeling, steps, synthetic
from data_pipeline.common import read_csv
from data_pipeline.sources import load_sources

sys.path.insert(0, str(_fakes.REPO_ROOT / "tools"))
import evaluate as ev  # noqa: E402
import label_session as ls  # noqa: E402


class TestLabeling(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        synthetic.write_dataset_dir(self.root, n_sources=1, n_events=6)
        (self.src,), _ = load_sources(self.root)
        steps.prepare(self.root, self.src)
        steps.diarize(self.root, self.src, "fake")
        steps.candidates(self.root, self.src)
        steps.transcribe(self.root, self.src, "fake")
        steps.autolabel(self.root, self.src)

    def tearDown(self):
        self._tmp.cleanup()

    def test_blind_existing_tool_and_resume(self):
        read = []
        real_read = labeling.read_json

        def spy(path):
            read.append(Path(path).name)
            return real_read(path)

        answers = iter(["b", "s", "q"])
        played = []
        out = io.StringIO()
        with mock.patch.object(labeling, "read_json", spy), mock.patch.object(ls, "label_loop", wraps=ls.label_loop) as loop, \
                contextlib.redirect_stdout(out):
            path = labeling.label_source(self.root, "yapay_00", "ege", ask=lambda _: next(answers),
                                         play=lambda a, sr: played.append(a.shape))
        self.assertEqual(loop.call_count, 1)  # mevcut aracın döngüsü
        items = loop.call_args.args[1]
        self.assertTrue(all(set(it) == {"utt", "onset_ms"} for it in items))  # etiket/şüpheli taşınmaz
        self.assertNotIn("labels_auto.json", read)
        for word in ("auto", "otomatik", "suspicious", "şüpheli:"):
            self.assertNotIn(word, out.getvalue())
        rows = read_csv(path)
        self.assertEqual([r["label"] for r in rows], ["backchannel", "interruption"])
        self.assertEqual(played[0], (5 * 16000, 2))
        answers = iter(["d", "q"])
        with contextlib.redirect_stdout(io.StringIO()):
            labeling.label_source(self.root, "yapay_00", "ege", ask=lambda _: next(answers), play=lambda a, sr: None)
        self.assertEqual([int(r["utt"]) for r in read_csv(path)], [1, 2, 3])  # kaldığı yerden

    def _write(self, labeler, labels):
        d = self.root / "labels"
        d.mkdir(exist_ok=True)
        by = {}
        for (sid, utt), lab in labels.items():
            by.setdefault(sid, []).append({"session": sid, "utt": utt, "onset_ms": utt * 1000, "label": lab,
                                           "labeler": labeler, "suspicious": ""})
        for sid, rows in by.items():
            with open(d / f"{sid}_{labeler}.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=ls.FIELDS, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)

    def test_kappa_requires_100(self):
        classes = ["backchannel", "interruption", "other"]
        a = {(f"k{i % 3}", i): classes[i % 3] for i in range(120)}
        b = {k: (v if k[1] % 7 else "backchannel") for k, v in a.items()}
        self._write("ege", a)
        self._write("ortak", b)
        r = labeling.kappa(self.root, "ege", "ortak")
        keys = sorted(a)
        self.assertEqual(r["n"], 120)
        self.assertAlmostEqual(r["kappa"], round(ev.cohen_kappa([a[k] for k in keys], [b[k] for k in keys]), 4))
        self.assertTrue(r["enough"])
        self.assertEqual(len(r["disagreements"]), sum(a[k] != b[k] for k in keys))
        self._write("az", {k: v for k, v in list(a.items())[:60]})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(["kappa", "--labelers", "ege", "az", "--data-dir", str(self.root)])
        self.assertEqual(code, 1)
        self.assertIn("40 eksik", out.getvalue())


if __name__ == "__main__":
    unittest.main()
