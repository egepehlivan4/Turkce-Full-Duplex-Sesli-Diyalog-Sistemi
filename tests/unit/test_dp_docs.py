"""README veri hattı bölümü koda bağlı: her alt komut belgelenmiş; lisans seçilmemiş (LICENSE yok)."""

import unittest
from pathlib import Path

import _fakes  # noqa: F401
from data_pipeline import __main__ as cli

ROOT = Path(__file__).resolve().parents[2]


class TestDocs(unittest.TestCase):
    def test_every_command_in_readme(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        sub = next(a for a in cli.build_parser()._actions if a.dest == "step")
        for name in sub.choices:
            self.assertIn(f"python -m data_pipeline {name}", readme, name)
        self.assertIn("tests/e2e/veri_hatti_yapay.py", readme)

    def test_license_listed_not_chosen(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("## 11. Lisans seçenekleri ve uyum (karar verilmedi)", readme)
        self.assertIn("GPL-3.0-or-later", readme)  # piper-tts
        self.assertFalse(any((ROOT / n).exists() for n in ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING")))
        card = (ROOT / "docs" / "model-karti-sablonu.md").read_text(encoding="utf-8")
        for part in ("## Eğitim verisi", "## Değerlendirme", "Kestirme denetimi", "## Lisans ve etik"):
            self.assertIn(part, card)


if __name__ == "__main__":
    unittest.main()
