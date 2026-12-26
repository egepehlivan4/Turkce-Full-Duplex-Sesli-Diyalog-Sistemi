"""Paylaşım çıktısı yalnızca bağlantı + zaman damgası + etiket; ses ya da metin sızarsa BAŞARISIZ."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _fakes  # noqa: F401
from data_pipeline import share, steps, synthetic
from data_pipeline.common import read_json
from data_pipeline.sources import load_sources


class TestShare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        synthetic.write_dataset_dir(cls.root, n_sources=2, n_events=6)
        cls.srcs, _ = load_sources(cls.root)
        for s in cls.srcs:
            steps.prepare(cls.root, s)
            steps.diarize(cls.root, s, "fake")
            steps.candidates(cls.root, s)
            steps.transcribe(cls.root, s, "fake")
            steps.autolabel(cls.root, s)
        cls.urls = {s.url for s in cls.srcs}
        cls.bigrams = share.transcript_bigrams(cls.root, cls.srcs)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_export_only_link_time_label(self):
        r = share.export(self.root, self.srcs, "p1", "auto")
        text = r["path"].read_text(encoding="utf-8")
        lines = text.splitlines()
        self.assertEqual(lines[0], "url,start_s,end_s,label")
        self.assertEqual(r["n"], len(lines) - 1)
        self.assertGreater(r["n"], 0)
        self.assertNotIn("unclear", text)
        for s in self.srcs:  # kaynak metni / yerel yol / kimlik yok
            self.assertNotIn(str(s.local_path), text)
            tr = read_json(steps.paths(self.root, s.source_id)["trans"])
            words = [w["word"] for w in tr["words"]]
            for a, b in zip(words, words[1:]):
                self.assertNotIn(f"{a} {b}", text)

    def _bad(self, content: bytes):
        p = self.root / "share" / "kotu.csv"
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(content)
        with self.assertRaises(share.ShareLeak):
            share.validate(p, self.urls, self.bigrams)

    def test_leaks_fail(self):
        url = sorted(self.urls)[0]
        ok = f"url,start_s,end_s,label\n{url},1.000,1.400,backchannel\n".encode()
        p = self.root / "share" / "iyi.csv"
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(ok)
        self.assertEqual(share.validate(p, self.urls, self.bigrams), 1)
        phrase = sorted(self.bigrams)[0]
        self._bad(f"url,start_s,end_s,label,text\n{url},1,2,backchannel,{phrase}\n".encode())  # fazla sütun
        self._bad(f"url,start_s,end_s,label\n{url},1,2,{phrase}\n".encode())  # etikette metin
        self._bad(f"url,start_s,end_s,label\n{url},{phrase},2,backchannel\n".encode())  # zamanda metin
        self._bad(ok + f"# {phrase}\n".encode())  # yorum satırında metin
        self._bad(b"RIFF\x24\x00\x00\x00WAVEfmt " + ok)  # ses baytı
        self._bad(ok + b"\x00\x01\x02")
        self._bad(f"url,start_s,end_s,label\nhttps://baska.example/x,1,2,backchannel\n".encode())

    def test_export_removes_file_on_leak(self):
        with mock.patch.object(share, "FIELDS", ["url", "start_s", "end_s", "label", "asr_text"]):
            with self.assertRaises(share.ShareLeak):
                share.export(self.root, self.srcs, "p2", "auto")
        self.assertFalse((self.root / "share" / "p2.csv").exists())


if __name__ == "__main__":
    unittest.main()
