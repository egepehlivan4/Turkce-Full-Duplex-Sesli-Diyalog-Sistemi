"""modules/features.py: yapay sesle, donanımsız ve modelsiz."""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modules import features as ft  # noqa: E402
from modules.context import EMPTY_CONTEXT, AssistantContext  # noqa: E402
from modules.decision import AsrAttempt, DecisionEngine  # noqa: E402

SR = 16000


def _same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(
        (math.isnan(a[k]) and math.isnan(b[k])) or a[k] == b[k] for k in a
    )


def _signal(after_cut: str = "silence", f0: float = 150.0, total_s: float = 2.0, change_ms: float = 1600.0) -> np.ndarray:
    t = np.arange(int(SR * total_s)) / SR
    rng = np.random.default_rng(0)
    x = 0.001 * rng.standard_normal(len(t))
    speech = (t >= 1.0) & (t < 1.4)
    x[speech] += 0.2 * np.sin(2 * np.pi * f0 * t[speech])
    late = t >= change_ms / 1000.0  # kesimden sonra (W500: onset 1000 + 500 - 30 = 1470 ms)
    if after_cut == "loud":
        x[late] += 0.5 * np.sin(2 * np.pi * 300 * t[late])
    return x.astype(np.float32)


def _snapshot(signal, window=500, vad_after_cut=0.05, asr=None, context=EMPTY_CONTEXT, onset_ms=1000.0, change_ms=1600.0):
    engine = DecisionEngine(SR, lead_ms=30)
    for i in range(0, len(signal), 320):
        engine.push_audio(signal[i : i + 320], i / SR)
        end = (i + 320) / SR * 1000
        if (i // 320) % 2:  # 32 ms'de bir yaklaşık VAD penceresi
            p = 0.9 if 1000 < end <= 1400 else (vad_after_cut if end > change_ms else 0.05)
            engine.push_vad(end, p)
    engine.begin(1, onset_ms, onset_ms + 250)
    for a in asr or ():
        engine.add_asr(a)
    return engine.snapshot(window, context)


class TestNoLeak(unittest.TestCase):
    def test_audio_vad_asr_after_cut_do_not_change_features(self):
        early = AsrAttempt(300, "evet", 0.2, -0.5, 40, 0.0, 0.0)
        late = AsrAttempt(520, "dur bir dakika", 0.0, -0.1, 40, 0.0, 99.0)  # kesimden sonra bitiyor
        a = ft.extract(_snapshot(_signal("silence"), asr=[early]))
        b = ft.extract(_snapshot(_signal("loud"), vad_after_cut=0.99, asr=[early, late]))
        self.assertTrue(_same(a.values, b.values), (a.values, b.values))
        for w in (300, 750):
            change = max(1000 + w - 30, 1250) + 20  # bu pencerenin kesiminden hemen sonra
            quiet = ft.extract(_snapshot(_signal("silence", change_ms=change), w, change_ms=change))
            loud = ft.extract(_snapshot(_signal("loud", change_ms=change), w, vad_after_cut=0.99, change_ms=change))
            self.assertTrue(_same(quiet.values, loud.values), w)

    def test_audio_before_cut_changes_features(self):
        a = ft.extract(_snapshot(_signal(f0=150.0)))
        b = ft.extract(_snapshot(_signal(f0=250.0)))
        self.assertNotAlmostEqual(a.values["f0_mean_hz"], b.values["f0_mean_hz"], delta=50)


class TestAcoustic(unittest.TestCase):
    def test_f0_and_energy(self):
        for f0 in (120.0, 220.0):
            v = ft.extract(_snapshot(_signal(f0=f0))).values
            self.assertAlmostEqual(v["f0_mean_hz"], f0, delta=f0 * 0.03)
            self.assertGreater(v["f0_voiced_frac"], 0.7)  # 400 ms ses / 470 ms kesim
        snap = _snapshot(_signal())
        self.assertEqual(len(snap.pre_audio), SR // 2)  # onset öncesi 500 ms
        v = ft.extract(snap).values
        self.assertGreater(v["energy_max_db"], 30.0)  # 0.2 genlik vs 0.001 taban
        self.assertEqual(v["cut_ms"], 470.0)
        self.assertEqual(v["vad_max"], 0.9)

    def test_no_pre_onset_audio_gives_nan_energy(self):
        snap = _snapshot(_signal(), onset_ms=0.0)
        self.assertEqual(len(snap.pre_audio), 0)
        v = ft.extract(snap).values
        self.assertTrue(math.isnan(v["energy_mean_db"]))
        self.assertFalse(math.isnan(v["vad_mean"]))


class TestAsrAndContext(unittest.TestCase):
    def test_missing_asr_and_context_are_nan(self):
        v = ft.extract(_snapshot(_signal())).values
        for name in ft.ASR + ft.CONTEXT:
            self.assertTrue(math.isnan(v[name]), name)

    def test_asr_values(self):
        a = AsrAttempt(300, "Hayır, ama neden?", 0.3, -0.7, 40, 0.0, 0.0)
        v = ft.extract(_snapshot(_signal(), asr=[a])).values
        self.assertEqual((v["asr_has_text"], v["asr_n_words"], v["asr_no_speech_prob"]), (1.0, 3.0, 0.3))
        self.assertEqual((v["lex_onay"], v["lex_itiraz"], v["lex_soru"], v["lex_durdurma"]), (0.0, 1.0, 1.0, 0.0))
        empty = ft.extract(_snapshot(_signal(), asr=[AsrAttempt(300, "", 0.9, -1.0, 40, 0.0, 0.0)])).values
        self.assertEqual((empty["asr_has_text"], empty["lex_onay"]), (0.0, 0.0))

    def test_lexicon(self):
        self.assertEqual(ft.lexicon_groups("Hı hı, tamam")["lex_onay"], 1.0)
        self.assertEqual(ft.lexicon_groups("Bir dakika lütfen")["lex_durdurma"], 1.0)
        self.assertEqual(ft.lexicon_groups("Ne yazık ki")["lex_soru"], 0.0)
        self.assertEqual(ft.lexicon_groups("Peki ne zaman")["lex_soru"], 1.0)
        self.assertEqual(ft.lexicon_groups("şey ben aslında dur")["lex_durdurma"], 0.0)  # ilk 3 kelime

    def test_context_values(self):
        ctx = AssistantContext("Kaydınız var mı?", "Kaydınız varsa", 2, 900.0, True, False)
        v = ft.extract(_snapshot(_signal(), context=ctx)).values
        self.assertEqual(
            [v[n] for n in ft.CONTEXT], [0.0, 1.0, 2.0, 900.0]
        )


class TestSets(unittest.TestCase):
    def test_sets_and_order(self):
        self.assertEqual(ft.FEATURE_SETS["y5"][: len(ft.FEATURE_SETS["y3"])], ft.FEATURE_SETS["y3"])
        self.assertEqual(set(ft.FEATURE_SETS["y5"]) - set(ft.FEATURE_SETS["y3"]), set(ft.CONTEXT))
        f = ft.extract(_snapshot(_signal()))
        self.assertEqual(tuple(f.values), ft.FEATURE_SETS["y5"])
        self.assertGreaterEqual(f.compute_ms, 0.0)
        self.assertEqual(f.vector(ft.FEATURE_SETS["y3"]).shape, (len(ft.FEATURE_SETS["y3"]),))
        self.assertFalse(any("total" in n or "ratio" in n for n in ft.FEATURE_SETS["y5"]))
        self.assertEqual(len(ft.feature_signature()), 16)


if __name__ == "__main__":
    unittest.main()
