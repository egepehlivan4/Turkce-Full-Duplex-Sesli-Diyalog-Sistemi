"""sources.csv: izin durumu boş/ret olan kaynak işlenmez; indirici yok, yalnızca yerel dosya."""

import tempfile
import unittest
from pathlib import Path

import _fakes  # noqa: F401
from data_pipeline import sources as src

HEADER = ",".join(src.FIELDS) + "\n"


class TestSources(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "raw").mkdir()
        for name in ("a.wav", "b.wav", "c.wav", "d.wav"):
            (self.root / "raw" / name).write_bytes(b"RIFF")

    def tearDown(self):
        self._tmp.cleanup()

    def _write(self, lines):
        (self.root / "sources.csv").write_text(HEADER + "".join(l + "\n" for l in lines), encoding="utf-8")

    def test_empty_or_denied_permission_skipped(self):
        self._write([
            "k1,https://e.org/1,podcast,CC-BY-4.0,acik_lisans,raw/a.wav,,",
            "k2,https://e.org/2,tartisma,?, ,raw/b.wav,,",
            "k3,https://e.org/3,sohbet,?,beklemede,raw/c.wav,,",
            "k4,https://e.org/4,roportaj,?,Ret: yapımcı izin vermedi,raw/d.wav,,",
            "k5,https://e.org/5,podcast,?,yazili_izin,raw/yok.wav,,",
            "k6,https://e.org/6,podcast,?,yazili_izin,,,",
            *[f"n{i},https://e.org/n{i},podcast,?,{v},raw/a.wav,," for i, v in enumerate(
                ("izin yok", "-", "?", "reddedildi", "izin bekleniyor", "pending", "denied", "TBD", "none"))],
        ])
        ok, skipped = src.load_sources(self.root)
        self.assertEqual([s.source_id for s in ok], ["k1"])
        self.assertEqual([sid for sid, _ in skipped], ["k2", "k3", "k4", "k5", "k6", *[f"n{i}" for i in range(9)]])
        self.assertIn("boş", dict(skipped)["k2"])
        self.assertIn("yerel dosya yok", dict(skipped)["k5"])
        self.assertIn("indirici yok", dict(skipped)["k6"])

    def test_url_is_not_fetched_and_local_path_resolved(self):
        self._write(["k1,https://e.org/1,podcast,CC-BY-4.0,acik_lisans,raw/a.wav,raw/b.wav;raw/c.wav,"])
        (s,), _ = src.load_sources(self.root)
        self.assertEqual(s.local_path, self.root / "raw" / "a.wav")
        self.assertEqual(s.channels, (self.root / "raw" / "b.wav", self.root / "raw" / "c.wav"))

    def test_format_errors(self):
        for line, msg in (("k 1,https://e.org,podcast,x,acik_lisans,raw/a.wav,,", "source_id"),
                          ("k1,https://e.org,radyo,x,acik_lisans,raw/a.wav,,", "tür"),
                          ("k1,,podcast,x,acik_lisans,raw/a.wav,,", "url")):
            self._write([line])
            with self.assertRaisesRegex(ValueError, msg):
                src.load_sources(self.root)
        self._write(["k1,https://e.org,podcast,x,acik_lisans,raw/a.wav,,", "k1,https://e.org,podcast,x,acik_lisans,raw/b.wav,,"])
        with self.assertRaisesRegex(ValueError, "tekrarlanan"):
            src.load_sources(self.root)

    def test_example_template_parses(self):
        ex = Path(src.__file__).with_name("sources.example.csv")
        (self.root / "raw" / "ornek_podcast_01.wav").write_bytes(b"RIFF")
        ok, skipped = src.load_sources(self.root, path=ex)
        self.assertEqual([s.source_id for s in ok], ["ornek_podcast_01"])
        self.assertEqual([sid for sid, _ in skipped], ["ornek_tartisma_01"])

    def test_no_downloader(self):
        text = "".join(p.read_text(encoding="utf-8") for p in Path(src.__file__).parent.glob("*.py"))
        for banned in ("urllib.request", "requests.get", "yt_dlp", "youtube_dl", "urlopen"):
            self.assertNotIn(banned, text)


if __name__ == "__main__":
    unittest.main()
