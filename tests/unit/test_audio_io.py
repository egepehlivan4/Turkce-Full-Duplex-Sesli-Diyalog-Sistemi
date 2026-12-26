"""
SpeakerOut çalınan süre muhasebesi için donanımsız testler
(sounddevice _fakes içinde sahte; callback elle çağrılır).

Çalıştırma (repo kökünden):
    python -m unittest discover -s tests/unit -v
"""

import queue
import threading
import unittest

import _fakes  # noqa: F401  (sounddevice vb. sahte modülleri kurar)
import numpy as np

from modules.audio_io import SpeakerOut

SR = 16000
FRAMES = 320  # 20 ms


class _HookQueue(queue.Queue):
    """get_nowait() bir öğe aldıktan SONRA, callback dönmeden önce bir
    kez hook çalıştırır (callback ile play() arasındaki yarışı zorlar)."""

    hook = None

    def get_nowait(self):
        item = super().get_nowait()
        hook, self.hook = self.hook, None
        if hook is not None:
            hook()
        return item


class TestSpeakerPlayedMs(unittest.TestCase):
    def setUp(self):
        self.speaker = SpeakerOut(sample_rate=SR, chunk_ms=20)
        self.speaker._queue = _HookQueue()
        self.out = np.zeros((FRAMES, 1), dtype=np.float32)

    def _cb(self):
        self.speaker._callback(self.out, FRAMES, None, None)

    def test_counts_played_blocks_and_resets_on_play(self):
        sid = self.speaker.play(np.ones(SR, dtype=np.float32), SR)
        self._cb()
        self._cb()
        self.assertEqual(self.speaker.playback_position(), (sid, 40.0))
        sid2 = self.speaker.play(np.ones(SR, dtype=np.float32), SR)
        self.assertNotEqual(sid, sid2)
        self.assertEqual(self.speaker.playback_position(), (sid2, 0.0))

    def test_old_sentence_block_is_not_counted_for_new_sentence(self):
        """Callback eski cümlenin bloğunu aldıktan sonra play() yeni cümleye
        geçerse o blok yeni cümlenin süresine YAZILMAZ."""
        self.speaker.play(np.ones(SR, dtype=np.float32), SR)
        self._cb()  # eski cümle 20 ms çaldı
        new_ids = []

        def switch_sentence():
            t = threading.Thread(
                target=lambda: new_ids.append(self.speaker.play(np.ones(SR, dtype=np.float32), SR))
            )
            t.start()
            t.join(timeout=0.2)  # yeni kodda play() kilitte bekler; eski kodda hemen biter
            self._switch_thread = t

        self.speaker._queue.hook = switch_sentence
        self._cb()  # eski cümlenin ikinci bloğu
        self._switch_thread.join(timeout=2.0)
        self.assertEqual(len(new_ids), 1)
        sid, played = self.speaker.playback_position()
        self.assertEqual(sid, new_ids[0])
        self.assertEqual(played, 0.0, "eski cümlenin bloğu yeni cümlenin süresine yazıldı")

    def test_stop_keeps_played_time_of_stopped_sentence(self):
        sid = self.speaker.play(np.ones(SR, dtype=np.float32), SR)
        self._cb()
        self.speaker.stop()
        self._cb()  # kuyruk boş: sessizlik, süre artmaz
        self.assertEqual(self.speaker.playback_position(), (sid, 20.0))


class TestStreamLatency(unittest.TestCase):
    """Giriş/çıkış stream'inin bildirdiği gecikme (sn) okunabilir."""

    def test_mic_and_speaker_report_stream_latency(self):
        from modules.audio_io import MicStream

        mic = MicStream()
        self.assertIsNone(mic.latency_s)  # stream açılmadan
        mic.start()
        mic._stream.latency = 0.0123
        self.assertEqual(mic.latency_s, 0.0123)
        speaker = SpeakerOut(sample_rate=SR, chunk_ms=20)
        speaker._stream.latency = 0.0456
        self.assertEqual(speaker.latency_s, 0.0456)


if __name__ == "__main__":
    unittest.main()
