"""Ses seviyesi: çerçeve RMS (dB), WAV'ın iki kanalı, canlı seviye thread'i
(kayıttaki mikrofon ve FİİLEN çalan hoparlör sesi, kesintide kesilir; kayıt
kilidi alınmaz)."""

import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from modules.controller import SessionRecorder, _write_stereo_wav
from ui import levels
from ui.events import EventBus

SR = 16000


def tone(amp, seconds, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class TestFrames(unittest.TestCase):
    def test_frame_db(self):
        db = levels.frame_db(np.concatenate([tone(0.1, 0.1), np.zeros(1600, np.float32)]), SR)
        self.assertEqual(len(db), 10)  # 0,2 sn / 20 ms
        self.assertAlmostEqual(db[2], 20 * np.log10(0.1 / np.sqrt(2)), delta=0.2)  # -23 dB
        self.assertEqual(db[-1], levels.FLOOR_DB)  # sessizlik konuşma gibi görünmez

    def test_wav_two_channels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.wav"
            left = np.concatenate([tone(0.5, 0.2), np.zeros(3200, np.float32)])
            right = np.concatenate([np.zeros(3200, np.float32), tone(0.05, 0.2)])
            _write_stereo_wav(path, left, right, SR)
            lv = levels.wav_levels(path)
            self.assertEqual((lv["dt"], len(lv["mic"]), len(lv["hop"])), (0.02, 20, 20))
            self.assertEqual((lv["mic"][3], lv["mic"][15]), (-9, -100))
            self.assertEqual((lv["hop"][3], lv["hop"][15]), (-100, -29))
            self.assertIs(levels.wav_levels(path), lv)  # önbellek


class TestLiveLevels(unittest.TestCase):
    def test_mic_speaker_interrupt_and_no_lock(self):
        rec = SessionRecorder(sample_rate=SR)
        now = [rec.session_start + 1.0]
        for _ in range(25):  # 0,5 sn mikrofon, 20 ms'lik parçalar
            rec.add_mic_chunk(tone(0.1, 0.02), SR)
        m0 = rec.mic_offset_samples() / SR
        # asistan: mikrofon başlangıcından 0,1 sn sonra çalmaya başladı, 0,3'te kesildi
        rec.add_speaker_audio(rec.session_start + m0 + 0.1, tone(0.3, 1.0, 22050), 22050)
        rec.mark_interrupt(rec.session_start + m0 + 0.3)
        bus = EventBus()
        sub, _ = bus.subscribe()
        lv = levels.LiveLevels(rec, logger_start=rec.session_start - 2.0, publish=bus.publish, clock=lambda: now[0])
        with rec._lock:  # ana thread kilidi tutuyor olsa bile seviye okunur
            done = threading.Event()
            threading.Thread(target=lambda: (lv.tick(final=True), done.set())).start()
            self.assertTrue(done.wait(2), "seviye thread'i kayıt kilidini bekledi")
        batch = sub.queue.get_nowait()[1]
        self.assertEqual(bus.subscribe()[1], [])  # geçmişe yazılmadı
        self.assertEqual((batch["k0"], len(batch["mic"]), batch["dt"]), (0, 25, 0.02))
        self.assertAlmostEqual(batch["t_bas"], 2.0 + m0, places=5)
        self.assertTrue(all(abs(v - (-23)) <= 1 for v in batch["mic"]))
        hop = batch["hop"]
        self.assertEqual(hop[:5], [-100] * 5)  # henüz çalmıyor
        self.assertTrue(all(abs(v - (-13)) <= 1 for v in hop[6:14]))  # 0,3 genlik = -13 dB
        self.assertEqual(hop[16:], [-100] * 9)  # kesintiden sonra duyulmadı
        self.assertIsNone(lv.tick(final=True))  # yeni ses yok

    def test_waits_for_speaker_lag(self):
        rec = SessionRecorder(sample_rate=SR)
        for _ in range(10):
            rec.add_mic_chunk(tone(0.1, 0.02), SR)
        m0 = rec.mic_offset_samples() / SR
        now = [rec.session_start + m0 + 0.1 + 0.15]  # 0,1 sn'lik ses "duyulmuş" sayılır
        got = []
        lv = levels.LiveLevels(rec, rec.session_start, lambda b, keep: got.append(b), clock=lambda: now[0])
        lv.tick()
        self.assertEqual(len(got[0]["mic"]), 5)
        now[0] += 1.0
        lv.tick()
        self.assertEqual((got[1]["k0"], len(got[1]["mic"])), (5, 5))


if __name__ == "__main__":
    unittest.main()
