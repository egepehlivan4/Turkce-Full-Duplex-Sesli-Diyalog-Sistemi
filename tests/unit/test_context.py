"""
modules/context.py için donanımsız testler: is_question (Türkçe), söylenen
kısım tahmini ve yalnızca t anına kadarki bilgiyi kullanan bağlam.

Çalıştırma (repo kökünden):
    python -m unittest discover -s tests/unit -v
"""

import unittest

from _fakes import CHUNK  # noqa: F401  (önce sahte modülleri kurar)
from modules.context import (
    PlaybackSegment,
    build_context,
    is_question,
    spoken_prefix,
    turkish_lower,
)

QUESTIONS = [
    "Yarın gelecek misin?",
    "Yarın gelecek misin",
    "Bunu sen mi yaptın",
    "Saat kaçta açılıyor",
    "Nerede buluşalım",
    "Neden geç kaldın",
    "Nasılsın",
    "Kim aradı",
    "Hangi gün uygun",
    "İyi misiniz",
    "İYİ MİSİNİZ",
    "Doktor geldi mi",
    "Aç mısın",
    "AÇ MISIN",
    "Orada mıydı",
    "Yardımcı olabilir miyim",
    "Hazır mıyız",
    "Gerçekten öyle muydu",
    "Bu doğru mudur",
    "Ne zaman başlıyoruz",
    "Siz de gelir misiniz",
    "Randevu yarın mı",
]

NOT_QUESTIONS = [
    "Bu bir kitap.",
    "Yarın geleceğim.",
    "Mısır çok güzel.",
    "MISIR ÇOK GÜZEL",
    "Kimya dersi zor.",
    "Nehir taştı.",
    "Kaçak yolcu yakalandı.",
    "Mimar planı çizdi.",
    "Misafirler geldi.",
    "Mühendis burada.",
    "Hangar boş.",
    "Tamam, anladım.",
    "",
    None,
]


class TestIsQuestion(unittest.TestCase):
    def test_questions(self):
        for text in QUESTIONS:
            with self.subTest(text=text):
                self.assertTrue(is_question(text))

    def test_not_questions(self):
        for text in NOT_QUESTIONS:
            with self.subTest(text=text):
                self.assertFalse(is_question(text))

    def test_exclamations_with_ne_are_not_questions(self):
        for text in (
            "Ne yazık ki yarın gelemem.",
            "Ne güzel, sonuçlarınız normal.",
            "Ne hoş bir haber",
            "Ne mutlu size!",
            "Ne kadar güzel bir gün!",
            "Ne o ne bu, ikisi de olmaz.",
            "Ne ilaç ne de diyet işe yaradı.",
        ):
            with self.subTest(text=text):
                self.assertFalse(is_question(text))
        for text in (
            "Ne zaman gelirsiniz",
            "Ne kadar sürer",
            "Ne yazık ki gelemem, siz gelebilir misiniz",  # soru eki hâlâ soru
            "Ne güzel, peki ne zaman başlıyoruz?",
            "Şikayetiniz ne",
        ):
            with self.subTest(text=text):
                self.assertTrue(is_question(text))

    def test_example_count(self):
        self.assertGreaterEqual(len(QUESTIONS) + len(NOT_QUESTIONS), 20)

    def test_turkish_lower(self):
        self.assertEqual(turkish_lower("IŞIK İĞNE"), "ışık iğne")


class TestContext(unittest.TestCase):
    def setUp(self):
        self.segments = [
            PlaybackSegment("Merhaba size nasıl yardımcı olabilirim", 0.0, 2000.0, end_s=2.0, completed=True),
            PlaybackSegment("Randevunuz yarın saat onda", 2.2, 2000.0, end_s=4.2, completed=True),
        ]

    def test_spoken_prefix_is_proportional(self):
        self.assertEqual(spoken_prefix("bir iki üç dört", 1000.0, 2000.0), "bir iki")
        self.assertEqual(spoken_prefix("bir iki üç dört", 0.0, 2000.0), "")
        self.assertEqual(spoken_prefix("bir iki üç dört", 5000.0, 2000.0), "bir iki üç dört")

    def test_context_mid_second_sentence(self):
        ctx = build_context(self.segments, 3.2)  # ikinci cümlenin 1000. ms'si
        self.assertEqual(ctx.prev_sentence, "Merhaba size nasıl yardımcı olabilirim")
        self.assertTrue(ctx.prev_is_question)
        self.assertEqual(ctx.current_spoken, "Randevunuz yarın")
        self.assertEqual(ctx.spoken_words, 2)
        self.assertAlmostEqual(ctx.ms_since_sentence_start, 1000.0, places=6)
        self.assertFalse(ctx.current_is_question)

    def test_context_does_not_use_future(self):
        # t=1.0: ilk cümle henüz bitmemiş; bitiş bilgisi (end_s=2.0) ve
        # ikinci cümle bağlama sızmamalı.
        ctx = build_context(self.segments, 1.0)
        self.assertIsNone(ctx.prev_sentence)
        self.assertEqual(ctx.current_spoken, "Merhaba size")
        # Kesilen (completed=False) cümle "önceki tamamlanan cümle" sayılmaz.
        cut = [PlaybackSegment("Yarın gelecek misin", 0.0, 2000.0, end_s=0.5, completed=False)]
        self.assertIsNone(build_context(cut, 1.0).prev_sentence)

    def test_gap_between_sentences(self):
        ctx = build_context(self.segments, 2.1)
        self.assertEqual(ctx.prev_sentence, "Merhaba size nasıl yardımcı olabilirim")
        self.assertEqual((ctx.current_spoken, ctx.spoken_words, ctx.ms_since_sentence_start), ("", 0, None))


if __name__ == "__main__":
    unittest.main()
