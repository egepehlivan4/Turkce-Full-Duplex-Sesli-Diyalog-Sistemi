"""Karşı-olgu testi (kalıcı): geri bildirimde SES SABİTKEN yalnızca tepkinin
cümle içindeki yeri (ctx_ms_since_sentence_start, ctx_spoken_words) değişince
Y5 kararı DEĞİŞMEMELİ. demo2 bunu bozuyordu: aynı seste yalnızca konum
değişince P(interruption) 0,04 -> 0,73 (yönergeli veride konum türü ele
veriyordu, 20261225_215525).

1) Canlı yol (ContextStrategy, features.extract) her zaman: konumsuz model
   değişmez; konuma bakan model değişir (test gerçekten yakalayabiliyor).
2) Varsayılan model (BARGE_IN_MODEL_DIR, demo3) varsa onun gerçek geri
   bildirim örnekleri; yoksa nasıl üretileceği yazılarak atlanır (modeller git
   dışında).
"""

import itertools
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import _fakes  # noqa: F401  (sahte donanım kütüphaneleri)

sys.path.insert(0, str(_fakes.REPO_ROOT / "tools"))
from _synthetic import write_handmade_model  # noqa: E402
from config import SETTINGS  # noqa: E402
from modules.context import AssistantContext  # noqa: E402
from modules.strategies import create_strategy  # noqa: E402
from test_classifier_strategy import _snapshot  # noqa: E402

POSITIONS_MS = (0.0, 400.0, 1300.0, 2500.0, 4000.0, 8000.0)
SPOKEN_WORDS = (0, 1, 3, 6, 12)
MAKE_DEMO3 = "python tools/train_classifier.py 20261225_215525 --labeler yonerge --name demo3 --demo --drop-features energy"


def _decisions(strategy, voiced_ms: float) -> set:
    out = set()
    for ms, words in itertools.product(POSITIONS_MS, SPOKEN_WORDS):
        ctx = AssistantContext("Randevunuz yarın mı?", "Doktorunuz", words, ms, True, False)
        decision = strategy.on_window(_snapshot(voiced_ms, context=ctx))
        out.add((decision, round(strategy.last_details["p_interruption"], 12)))
    return out


class TestLivePath(unittest.TestCase):
    def test_position_free_model_is_invariant_and_test_has_teeth(self):
        with tempfile.TemporaryDirectory() as tmp:
            free = create_strategy("context", model_dir=write_handmade_model(
                Path(tmp) / "konumsuz", exclude=("position",), position_split=1500.0))
            leaky = create_strategy("context", model_dir=write_handmade_model(
                Path(tmp) / "konumlu", position_split=1500.0))
            for voiced in (200.0, 350.0, 600.0):  # aynı ses, farklı uzunluklar
                self.assertEqual(len(_decisions(free, voiced)), 1, voiced)
            # kestirmeli model: aynı seste konum kararı çeviriyor -> test bunu yakalar
            self.assertEqual({d for d, _ in _decisions(leaky, 350.0)}, {"INTERRUPT", "IGNORE"})


class TestDefaultModel(unittest.TestCase):
    def test_default_model_backchannels_ignore_position(self):
        from modules.tree_model import load_model_dir

        model_dir = Path(SETTINGS.barge_in_model_dir)
        if not (model_dir / "meta.json").exists() or not (model_dir / "dataset.csv").exists():
            self.skipTest(f"{model_dir} yok (modeller git dışında); üretmek için: {MAKE_DEMO3}")
        import train_classifier as tc

        meta, models = load_model_dir(model_dir, "y5")
        k = meta["classes"].index("interruption")
        rows = [r for r in tc.read_dataset(model_dir / "dataset.csv") if r["label"] == "backchannel"]
        self.assertTrue(rows)
        checked = 0
        for r in rows:
            if r["window_ms"] not in models:
                continue
            model, thr, names = models[r["window_ms"]]
            outcomes = set()
            for ms, words in itertools.product(POSITIONS_MS, SPOKEN_WORDS):
                row = dict(r, ctx_ms_since_sentence_start=ms, ctx_spoken_words=float(words))
                p = float(model.predict_proba(np.array([[row[n] for n in names]], dtype=np.float64))[0][k])
                outcomes.add((p >= thr, p))
            self.assertEqual(len(outcomes), 1, (r["session"], r["utt"], r["window_ms"], sorted(outcomes)[:3]))
            checked += 1
        self.assertGreater(checked, 0)
        self.assertFalse(math.isnan(thr))


if __name__ == "__main__":
    unittest.main()
