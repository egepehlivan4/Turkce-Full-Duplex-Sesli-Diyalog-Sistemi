""""Hıhıhı" döngüsü (20261226_165210): karar tiny'si "hı hı"da token sınırına
kadar "Hıhıhıhı..." üretti (616 ms; normali 120-150 ms).
- partial + karar tiny'si max_new_tokens (ASR_PARTIAL_MAX_NEW_TOKENS) alır; final almaz
- tekrar normalleştirmesi yalnızca özellikte (asr_repeat; onay sözlüğü), ham metin kalır
- replay --asr model: ölçülen süre varsayılanın 1,5 katını aşarsa uyarı"""

import contextlib
import dataclasses
import io
import math
import sys
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import _fakes  # noqa: F401  (sahte donanım kütüphaneleri)

sys.path.insert(0, str(_fakes.REPO_ROOT / "tools"))
import replay_session as rs  # noqa: E402
from config import SETTINGS  # noqa: E402
from modules import features as ft  # noqa: E402
from modules.asr import ASR  # noqa: E402
from modules.textproc import collapse_repeats  # noqa: E402
from test_classifier_strategy import _snapshot  # noqa: E402

LOOP = "Hıhıhıhıhıhıhıhıhıhıhıhıhıhıhıhıhıhıhıhıhıhıhıh"  # canlı logdaki gibi token sınırında yarım kuyruk


class TestCollapse(unittest.TestCase):
    def test_repeats_collapse_to_two(self):
        for raw in (LOOP, "hıhıhıhı", "hı hı hı", "Hı hı hı hı hı."):
            self.assertEqual(collapse_repeats(raw), ("hı hı", True), raw)
        self.assertEqual(collapse_repeats("dur dur dur dur"), ("dur dur", True))
        self.assertEqual(collapse_repeats("Hahahaha"), ("ha ha", True))

    def test_normal_text_unchanged(self):
        for raw, norm in (("Hı hı.", "hı hı"), ("Tamam.", "tamam"), ("Baba geldi.", "baba geldi"),
                          ("Dur adresiniz neresi?", "dur adresiniz neresi"), ("Hmmm", "hmmm"), ("", "")):
            self.assertEqual(collapse_repeats(raw), (norm, False), raw)


class TestFeature(unittest.TestCase):
    def _asr_features(self, text):
        snap = _snapshot(400.0)
        snap = snap.__class__(**{**snap.__dict__, "asr": SimpleNamespace(text=text, no_speech_prob=0.1, avg_logprob=-0.5)})
        return ft.extract(snap).values

    def test_loop_is_onay_plus_repeat_feature(self):
        v = self._asr_features(LOOP)
        self.assertEqual((v["lex_onay"], v["asr_repeat"], v["asr_n_words"]), (1.0, 1.0, 2.0))
        plain = self._asr_features("Hı hı.")
        self.assertEqual((plain["lex_onay"], plain["asr_repeat"]), (1.0, 0.0))  # aynı onay, tekrar ayrı özellik
        laugh = self._asr_features("Hahahaha")
        self.assertEqual((laugh["lex_onay"], laugh["asr_repeat"]), (0.0, 1.0))  # tekrar onay demek değil

    def test_no_asr_is_nan(self):
        snap = _snapshot(400.0)
        snap = snap.__class__(**{**snap.__dict__, "asr": None})
        self.assertTrue(math.isnan(ft.extract(snap).values["asr_repeat"]))


class _Model:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        return iter(()), None


class TestMaxNewTokens(unittest.TestCase):
    def test_partial_limited_final_not(self):
        asr = ASR(model_size="tiny")
        asr._model = _Model()
        audio = np.zeros(16000, dtype=np.float32)
        asr.transcribe_partial(audio, 16000)
        asr.transcribe_detailed(audio, 16000)  # final yolu
        partial, final = asr._model.calls
        self.assertEqual(partial["max_new_tokens"], SETTINGS.asr_partial_max_new_tokens)
        self.assertEqual(SETTINGS.asr_partial_max_new_tokens, 16)
        self.assertEqual((partial["beam_size"], partial["temperature"]), (1, 0.0))
        self.assertNotIn("max_new_tokens", final)

    def test_zero_means_no_limit(self):
        asr = ASR(model_size="tiny")
        asr._model = _Model()
        cfg = dataclasses.replace(SETTINGS, asr_partial_max_new_tokens=0)
        with mock.patch("modules.asr.SETTINGS", cfg):
            asr.transcribe_partial(np.zeros(16000, dtype=np.float32), 16000)
        self.assertNotIn("max_new_tokens", asr._model.calls[-1])


class TestReplaySlowWarning(unittest.TestCase):
    def _attempt(self, sleep_s):
        def transcribe(audio):
            time.sleep(sleep_s)
            return SimpleNamespace(text=LOOP, no_speech_prob=0.1, avg_logprob=-0.3)

        asr = rs.ModelAsr(100.0, 16000, transcribe=transcribe)
        asr.bind(2, 2)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            att = asr.attempt(300.0, np.zeros(1600, dtype=np.float32), 1.0)
        return asr, att, err.getvalue()

    def test_slow_measured_warns_but_virtual_clock_kept(self):
        asr, att, err = self._attempt(0.2)  # 200 ms > 1,5 x 100
        self.assertEqual(len(asr.warnings), 1)
        self.assertIn("UYARI", err)
        self.assertEqual(att.transcribe_ms, 100.0)  # sanal saat değişmez; yalnızca uyarı
        self.assertEqual(att.text, LOOP)  # ham metin

    def test_fast_no_warning(self):
        asr, _, err = self._attempt(0.0)
        self.assertEqual((asr.warnings, err), ([], ""))


if __name__ == "__main__":
    unittest.main()
