"""
StreamingASR (discard / final sonucunun partial'ı ezmemesi) ve VAD
(onset_ms) için donanımsız testler. Whisper ve silero modelleri sahte.

Çalıştırma (repo kökünden):
    python -m unittest discover -s tests/unit -v
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from _fakes import CHUNK  # noqa: F401  (önce sahte modülleri kurar)
from modules.asr import StreamingASR, TranscriptionResult
from modules.vad import VAD


class _FixedASR:
    def __init__(self, text: str):
        self.text = text

    def transcribe_detailed(self, audio, sample_rate, beam_size=None, temperature=None):
        return TranscriptionResult(text=self.text, no_speech_prob=0.0, avg_logprob=0.0)

    def transcribe_partial(self, audio, sample_rate):
        return self.transcribe_detailed(audio, sample_rate)


class TestStreamingASR(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        # Partial worker'ı test süresince fiilen boşta bırak.
        self.asr = StreamingASR(partial_interval_ms=600000, debug_dir=Path(self._tmp.name))
        self.asr._final_asr = _FixedASR("eski konuşma")
        self.asr._partial_asr = _FixedASR("partial")

    def tearDown(self):
        self.asr.close()
        self._tmp.cleanup()

    def test_final_of_old_utterance_does_not_overwrite_new_partial(self):
        self.asr.reset()
        self.asr.feed(np.ones(8000, dtype=np.float32) * 0.1)
        audio, utt = self.asr.close_utterance()

        self.asr.reset()  # yeni konuşma, final ASR hâlâ sürerken başladı
        self.asr._partial_text = "yeni partial"
        result = self.asr.transcribe_final(audio, utt)

        self.assertEqual(result.text, "eski konuşma")
        self.assertEqual(self.asr.get_partial(), "yeni partial")
        self.assertTrue((Path(self._tmp.name) / f"utt_{utt}.wav").exists())

    def test_final_sets_text_when_no_new_utterance(self):
        self.asr.reset()
        self.asr.feed(np.ones(8000, dtype=np.float32) * 0.1)
        self.assertEqual(self.asr.finalize().text, "eski konuşma")
        self.assertEqual(self.asr.get_partial(), "eski konuşma")

    def test_discard_closes_without_transcribing(self):
        self.asr._final_asr = None  # çağrılırsa AttributeError
        self.asr.reset()
        self.asr.feed(np.ones(8000, dtype=np.float32) * 0.1)
        self.asr._partials = [(1.0, "x", 1.0, 0.0, 0.0)]
        self.asr.discard()
        self.assertFalse(self.asr._active)
        self.assertEqual(self.asr.partials, [])
        self.assertEqual(self.asr.get_partial(), "")
        self.assertEqual(len(self.asr._audio), 0)


class _BlockingASR:
    """transcribe_detailed içinde bir Event'i bekleyen sahte model."""

    def __init__(self, text: str):
        import threading

        self.text = text
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def transcribe_detailed(self, audio, sample_rate, beam_size=None, temperature=None):
        self.calls += 1
        self.entered.set()
        self.release.wait(timeout=5.0)
        return TranscriptionResult(text=self.text, no_speech_prob=0.0, avg_logprob=0.0)

    def transcribe_partial(self, audio, sample_rate):
        return self.transcribe_detailed(audio, sample_rate)


class TestDecisionTranscribe(unittest.TestCase):
    """Karar tiny'si final ASR ya da başka bir tiny ile çakışmaz."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.asr = StreamingASR(partial_interval_ms=600000, debug_dir=Path(self._tmp.name))

    def tearDown(self):
        self.asr.close()
        self._tmp.cleanup()

    def test_decision_returns_none_while_another_decision_runs(self):
        import threading

        blocking = _BlockingASR("dur")
        self.asr._partial_asr = blocking
        audio = np.zeros(8000, dtype=np.float32)
        results = []
        t = threading.Thread(target=lambda: results.append(self.asr.transcribe_decision(audio)))
        t.start()
        self.assertTrue(blocking.entered.wait(timeout=3.0))
        self.assertIsNone(self.asr.transcribe_decision(audio), "ikinci tiny meşgulken çalıştı")
        blocking.release.set()
        t.join(timeout=3.0)
        self.assertEqual(results[0].text, "dur")
        self.assertEqual(blocking.calls, 1)

    def test_decision_returns_none_while_final_runs_and_final_waits_for_decision(self):
        import threading

        final = _BlockingASR("final")
        self.asr._final_asr = final
        self.asr._partial_asr = _FixedASR("dur")
        audio = np.zeros(8000, dtype=np.float32)
        t = threading.Thread(target=lambda: self.asr.transcribe_final(audio, 1))
        t.start()
        self.assertTrue(final.entered.wait(timeout=3.0))
        self.assertIsNone(self.asr.transcribe_decision(audio), "tiny final sürerken çalıştı")
        final.release.set()
        t.join(timeout=3.0)

        # Tersi: tiny sürerken final başlamaz, tiny bitince başlar.
        tiny = _BlockingASR("dur")
        self.asr._partial_asr = tiny
        self.asr._final_asr = final2 = _BlockingASR("final2")
        final2.release.set()
        t1 = threading.Thread(target=lambda: self.asr.transcribe_decision(audio))
        t1.start()
        self.assertTrue(tiny.entered.wait(timeout=3.0))
        t2 = threading.Thread(target=lambda: self.asr.transcribe_final(audio, 2))
        t2.start()
        t2.join(timeout=0.2)
        self.assertEqual(final2.calls, 0, "final, tiny sürerken başladı")
        tiny.release.set()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        self.assertEqual(final2.calls, 1)

    def test_final_never_overlaps_long_decision_tiny(self):
        """Tiny 2 sn'den uzun sürse bile final onunla aynı anda başlamaz."""
        import threading

        tiny = _BlockingASR("dur")
        final = _BlockingASR("final")
        final.release.set()
        self.asr._partial_asr = tiny
        self.asr._final_asr = final
        audio = np.zeros(8000, dtype=np.float32)
        t1 = threading.Thread(target=lambda: self.asr.transcribe_decision(audio))
        t1.start()
        self.assertTrue(tiny.entered.wait(timeout=3.0))
        t2 = threading.Thread(target=lambda: self.asr.transcribe_final(audio, 1))
        t2.start()
        t2.join(timeout=2.4)
        self.assertEqual(final.calls, 0, "final, bekleme süresi dolunca tiny ile aynı anda başladı")
        tiny.release.set()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        self.assertEqual(final.calls, 1)

    def test_final_waits_for_running_partial(self):
        """Partial döngüsü transcribe ederken final onunla aynı anda başlamaz."""
        import threading

        self.asr.close()
        self.asr = StreamingASR(partial_interval_ms=20, debug_dir=Path(self._tmp.name))
        partial = _BlockingASR("kısmi")
        final = _BlockingASR("final")
        final.release.set()
        self.asr._partial_asr = partial
        self.asr._final_asr = final
        self.asr.reset()
        self.asr.feed(np.zeros(8000, dtype=np.float32))
        self.assertTrue(partial.entered.wait(timeout=3.0), "partial döngüsü çalışmadı")
        audio, idx = self.asr.close_utterance()
        t = threading.Thread(target=lambda: self.asr.transcribe_final(audio, idx))
        t.start()
        t.join(timeout=0.3)
        self.assertEqual(final.calls, 0, "final, partial sürerken başladı")
        partial.release.set()
        t.join(timeout=3.0)
        self.assertEqual(final.calls, 1)

    def test_reset_without_partials_disables_partial_loop_flag(self):
        self.asr.reset(partials=False)
        self.assertFalse(self.asr._partials_enabled)
        self.asr.reset()
        self.assertTrue(self.asr._partials_enabled)


class TestTemperature(unittest.TestCase):
    """Karar tiny'si ve partial temperature=0.0 ile (yeniden deneme yok);
    final (small) whisper varsayılanını korur."""

    def setUp(self):
        from unittest import mock

        self._tmp = tempfile.TemporaryDirectory()
        self.asr = StreamingASR(partial_interval_ms=20, debug_dir=Path(self._tmp.name))
        self.partial_model = mock.MagicMock()
        self.partial_model.transcribe.return_value = ([], None)
        self.final_model = mock.MagicMock()
        self.final_model.transcribe.return_value = ([], None)
        self.asr._partial_asr._model = self.partial_model
        self.asr._final_asr._model = self.final_model
        self.audio = np.zeros(8000, dtype=np.float32)  # 500 ms

    def tearDown(self):
        self.asr.close()
        self._tmp.cleanup()

    def test_decision_tiny_uses_temperature_zero(self):
        self.asr.transcribe_decision(self.audio)
        kwargs = self.partial_model.transcribe.call_args.kwargs
        self.assertEqual((kwargs.get("temperature"), kwargs.get("beam_size")), (0.0, 1))

    def test_partial_loop_uses_temperature_zero(self):
        import time

        self.asr.reset()
        self.asr.feed(self.audio)
        deadline = time.perf_counter() + 3.0
        while not self.partial_model.transcribe.called and time.perf_counter() < deadline:
            time.sleep(0.01)
        self.assertTrue(self.partial_model.transcribe.called, "partial döngüsü çalışmadı")
        self.assertEqual(self.partial_model.transcribe.call_args.kwargs.get("temperature"), 0.0)

    def test_final_keeps_whisper_default_temperature(self):
        self.asr.transcribe_final(self.audio, 1)
        self.assertNotIn("temperature", self.final_model.transcribe.call_args.kwargs)


class _ScriptedVAD(VAD):
    """Gerçek VAD durum makinesi, sahte model olasılıklarıyla."""

    def __init__(self, probabilities, **kwargs):
        super().__init__(**kwargs)
        self._probs = list(probabilities)

    def _run_model(self, window):
        return self._probs.pop(0) if self._probs else 0.0


def _feed_all(vad: VAD, n_windows: int) -> list:
    events = []
    chunk = np.zeros(320, dtype=np.float32)  # 20 ms
    n_chunks = n_windows * 512 // 320 + 2
    for _ in range(n_chunks):
        vad.feed(chunk)
        events.extend(vad.events)
    return events


class TestVadOnset(unittest.TestCase):
    """(f) onset_ms = eşiği aşan İLK pencerenin başı (32 ms'lik pencereler)."""

    def test_onset_is_start_of_first_window_above_threshold(self):
        probs = [0.0] * 10 + [0.9] * 30
        vad = _ScriptedVAD(probs, threshold=0.5, min_speech_ms=250, min_silence_ms=500)
        events = _feed_all(vad, len(probs))
        start = next(e for e in events if e.kind == "SPEECH_START")
        self.assertEqual(start.onset_ms, 320.0)  # 10. pencere: [320, 352) ms
        self.assertEqual(start.timestamp_ms, 608.0)  # 352 + 250'yi geçen ilk pencere sonu

    def test_onset_resets_after_dip_below_threshold(self):
        probs = [0.0] * 5 + [0.9] * 2 + [0.1] * 5 + [0.9] * 20
        vad = _ScriptedVAD(probs, threshold=0.5, min_speech_ms=250, min_silence_ms=500)
        events = _feed_all(vad, len(probs))
        start = next(e for e in events if e.kind == "SPEECH_START")
        self.assertEqual(start.onset_ms, 12 * 32.0)  # kısa tepe sayılmaz

    def test_speech_end_has_no_onset(self):
        probs = [0.9] * 20 + [0.0] * 30
        vad = _ScriptedVAD(probs, threshold=0.5, min_speech_ms=250, min_silence_ms=500)
        events = _feed_all(vad, len(probs))
        kinds = [e.kind for e in events]
        self.assertEqual(kinds, ["SPEECH_START", "SPEECH_END"])
        self.assertEqual(events[0].onset_ms, 0.0)
        self.assertIsNone(events[1].onset_ms)


if __name__ == "__main__":
    unittest.main()
