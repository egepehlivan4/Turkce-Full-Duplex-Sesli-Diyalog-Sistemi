"""Katılımcıyı sil: önce liste + kodu yeniden yazma onayı; klasör, etiket,
tekrar CSV'leri ve diğer CSV'lerdeki satırlar; başkasınınkine dokunmaz."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import _fakes

sys.path.insert(0, str(_fakes.REPO_ROOT / "tools"))
import delete_participant as dp  # noqa: E402


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class TestDelete(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        r = self.res = Path(self.tmp.name) / "results"
        self.exp = r / "deney"
        for code in ("K01", "K02"):
            (self.exp / code).mkdir(parents=True)
            (self.exp / code / f"{code}-A-1.jsonl.enc").write_bytes(b"x")
            write_csv(r / "labels" / f"{code}-A-1_ege.csv", [{"session": f"{code}-A-1", "utt": 1, "label": "backchannel"}])
        write_csv(r / "replay" / "K01-A-1__vad_only.csv", [{"utt": 1}])
        write_csv(r / "models" / "m" / "dataset.csv", [{"session": "K01-A-1", "x": 1}, {"session": "K02-A-1", "x": 2},
                                                      {"session": "20261225_120347", "x": 3}])

    def tearDown(self):
        self.tmp.cleanup()

    def test_needs_confirmation(self):
        out = []
        self.assertFalse(dp.delete("K01", self.exp, self.res, ask=lambda _: "evet", out=out.append))
        self.assertTrue((self.exp / "K01").is_dir())
        self.assertTrue(any("SİLİNECEKLER" in line for line in out))
        self.assertTrue(any("1 satır" in line for line in out))

    def test_deletes_only_that_participant(self):
        self.assertTrue(dp.delete("K01", self.exp, self.res, ask=lambda _: "k01", out=lambda _: None))
        self.assertFalse((self.exp / "K01").exists())
        self.assertTrue((self.exp / "K02").is_dir())
        self.assertFalse((self.res / "labels" / "K01-A-1_ege.csv").exists())
        self.assertTrue((self.res / "labels" / "K02-A-1_ege.csv").exists())
        self.assertFalse((self.res / "replay" / "K01-A-1__vad_only.csv").exists())
        with open(self.res / "models" / "m" / "dataset.csv", encoding="utf-8") as f:
            self.assertEqual([r["session"] for r in csv.DictReader(f)], ["K02-A-1", "20261225_120347"])
        self.assertFalse(dp.delete("K01", self.exp, self.res, ask=lambda _: "K01", out=lambda _: None))
        with self.assertRaises(ValueError):
            dp.delete("Ayşe", self.exp, self.res)


if __name__ == "__main__":
    unittest.main()
