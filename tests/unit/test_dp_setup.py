"""Veri hattı kurulumu: ayrı bağımlılık dosyası, canlı bağımlılıklar değişmez,
data/ altındaki ses ve metin git dışında."""

import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class TestRequirements(unittest.TestCase):
    def test_data_requirements_separate(self):
        data = (ROOT / "data_pipeline" / "requirements-data.txt").read_text(encoding="utf-8")
        live = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("pyannote.audio>=4.0,<5", data)
        self.assertIn("torch>=2.8,<2.16", data)
        self.assertNotIn("pyannote", live)  # canlı sistem pyannote'a bağlı değil


@unittest.skipUnless(shutil.which("git") and (ROOT / ".git").exists(), "git yok")
class TestGitIgnore(unittest.TestCase):
    def _ignored(self, rel: str) -> bool:
        r = subprocess.run(["git", "check-ignore", "-q", rel], cwd=ROOT)
        return r.returncode == 0

    def test_audio_and_text_under_data_ignored(self):
        for rel in ("data/raw/kaynak.mp3", "data/raw/kaynak.wav", "data/work/k1/audio.wav",
                    "data/work/k1/words.json", "data/work/k1/candidates.json", "data/cloud/r1/requests.jsonl",
                    "data/datasets/d1/dataset.csv", "data/labels/k1_ege.csv", "data/share/paylasim.csv"):
            self.assertTrue(self._ignored(rel), rel)

    def test_metadata_tracked(self):
        self.assertFalse(self._ignored("data/sources.csv"))
        self.assertFalse(self._ignored("data/prompts/klinik_metinler.txt"))


if __name__ == "__main__":
    unittest.main()
