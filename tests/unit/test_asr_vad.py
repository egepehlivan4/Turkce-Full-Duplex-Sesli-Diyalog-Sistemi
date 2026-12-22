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

    def transcribe_detailed(self, audio, sample_rate, beam_size=None):
        return TranscriptionResult(text=self.text, no_speech_prob=0.0, avg_logprob=0.0)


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
