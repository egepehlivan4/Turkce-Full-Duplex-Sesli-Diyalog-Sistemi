"""LLM geçmişinde işaret yok (20261226_165210: geçmişteki "[kesildi]" LLM'e taklit
ettirildi ve seslendirildi). Kesilen cümlenin yalnızca çalınan kısmı + "…";
LLM çıktısındaki parantez içi sahne notları seslendirilmez, geçmişe girmez."""

import json
import tempfile
import time
import unittest
from pathlib import Path

from _fakes import FakeASR, Harness
from modules.controller import LISTEN, SPEAK
from modules.textproc import ELLIPSIS, played_part, strip_stage_notes


class TestFunctions(unittest.TestCase):
    def test_strip_stage_notes(self):
        self.assertEqual(strip_stage_notes("[kesildi]"), "")
        self.assertEqual(strip_stage_notes("(gülümser) ..."), "")
        self.assertEqual(strip_stage_notes("Tamam [kesildi] devam ediyorum."), "Tamam devam ediyorum.")
        self.assertEqual(strip_stage_notes("Elbette (kısa bir duraklama), yarın olur."), "Elbette, yarın olur.")
        self.assertEqual(strip_stage_notes("Saat 10'da gelin."), "Saat 10'da gelin.")
        self.assertEqual(strip_stage_notes("[1]"), "")

    def test_played_part_word_boundary(self):
        s = "Adresimiz Örnek Mahallesi, Ankara'dır."
        self.assertEqual(played_part(s, 3000.0, 3000.0), s)  # tamamı çalındı: işaret yok
        self.assertEqual(played_part(s, 0.0, 3000.0), "")
        self.assertEqual(played_part(s, 1500.0, 3000.0), "Adresimiz Örnek" + ELLIPSIS)  # yarım kelime sayılmaz
        self.assertEqual(played_part(s, 2050.0, 3000.0), "Adresimiz Örnek Mahallesi" + ELLIPSIS)  # virgül atılır
        self.assertEqual(played_part(s, 200.0, 3000.0), "")  # ilk kelime bitmedi
        self.assertNotIn("[", played_part(s, 1500.0, 3000.0))


class TestControllerHistory(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _events(self, h, name):
        h.c.logger.flush() if hasattr(h.c.logger, "flush") else None
        rows = [json.loads(line) for line in h.c.logger.path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [r for r in rows if r.get("event") == name]

    def test_interrupted_sentence_history_has_no_marker(self):
        sentence = "Adresimiz Örnek Mahallesi Ankara merkezde bulunuyor."
        h = Harness(self.tmp, asr=FakeASR(texts=("adres neresi", "dur")),
                    llm_kwargs={"sentences": (sentence,)}, tts_kwargs={"audio_s": 1.0})
        h.c._handle_speech_start()
        h.c._handle_speech_end()
        self.assertTrue(h.wait_for(lambda: h.state() == SPEAK))
        time.sleep(0.45)  # cümlenin ~yarısı çalsın
        h.c._handle_speech_start()  # Y1: hemen keser
        h.join_workers()
        self.assertEqual(h.state(), LISTEN)
        assistant = [m["content"] for m in h.c.history if m["role"] == "assistant"]
        self.assertEqual(len(assistant), 1)
        text = assistant[0]
        self.assertTrue(text.endswith(ELLIPSIS), text)
        self.assertNotIn("kesildi", text)
        self.assertNotIn("[", text)
        self.assertTrue(sentence.startswith(text[:-1]), text)
        self.assertLess(len(text), len(sentence))
        ends = self._events(h, "turn_end")
        self.assertTrue(ends[-1]["interrupted"])  # kesilme bilgisi logda
        self.assertEqual(ends[-1]["history_text"], text)

    def test_stage_note_sentence_not_spoken_nor_in_history(self):
        h = Harness(self.tmp, asr=FakeASR(texts=("adres",)),
                    llm_kwargs={"sentences": ("Adresimiz Ankara'dır.", "[kesildi]", "(gülümser) Başka bir şey?")},
                    tts_kwargs={"audio_s": 0.05})
        h.c._handle_speech_start()
        h.c._handle_speech_end()
        self.assertTrue(h.wait_for(lambda: len(h.c.history) == 2, timeout=5.0))
        h.join_workers()
        self.assertEqual(h.c.history[-1]["content"], "Adresimiz Ankara'dır. Başka bir şey?")
        self.assertEqual(h.tts.calls, 2)  # "[kesildi]" seslendirilmedi
        notes = [e for e in self._events(h, "llm_sentence") if e.get("stage_note")]
        self.assertEqual([(e["text"], e["spoken"]) for e in notes],
                         [("[kesildi]", None), ("(gülümser) Başka bir şey?", "Başka bir şey?")])


if __name__ == "__main__":
    unittest.main()
