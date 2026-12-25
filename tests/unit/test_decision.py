"""
modules/decision.py (karar motoru) için donanımsız testler.

Çalıştırma (repo kökünden):
    python -m unittest discover -s tests/unit -v
"""

import unittest

import numpy as np

from _fakes import CHUNK  # noqa: F401  (önce sahte modülleri kurar)
from modules.decision import TRIGGER_SPEECH_END, AsrAttempt, DecisionEngine

SR = 16000
WIN = 512  # VAD penceresi = 32 ms


def _feed(engine: DecisionEngine, probs, value_fn=lambda i: 0.0, t0=100.0):
    """Her VAD penceresi için 512 örnek ses + olasılık verir. Pencere i'nin
    örnekleri value_fn(i) değerini taşır (sızıntıyı görmek için)."""
    for i, p in enumerate(probs):
        engine.push_audio(np.full(WIN, value_fn(i), dtype=np.float32), arrival_s=t0 + (i + 1) * 0.032)
        engine.push_vad((i + 1) * 32.0, p)


class TestSnapshot(unittest.TestCase):
    def test_snapshot_does_not_contain_future_audio_or_vad(self):
        engine = DecisionEngine(SR)
        # Pencere i'nin sesi = i (sonradan gelen ses ayırt edilebilsin).
        probs = [0.0] * 10 + [0.9] * 40
        _feed(engine, probs, value_fn=lambda i: float(i))
        engine.begin(utt=1, onset_ms=320.0)
        snap = engine.snapshot(300)

        self.assertEqual(snap.end_ms, 620.0)
        self.assertEqual(len(snap.audio), int(0.300 * SR))
        self.assertLessEqual(float(snap.audio.max()), 620.0 // 32)  # 620 ms'yi içeren pencere = 19
        self.assertTrue(all(end <= 620.0 for end, _ in snap.vad_probs))
        self.assertTrue(all(end > 320.0 for end, _ in snap.vad_probs))
        self.assertFalse(snap.audio.flags.writeable, "snapshot sesi değiştirilebilir olmamalı")
        with self.assertRaises(Exception):
            snap.window_ms = 999  # frozen dataclass

    def test_voiced_ms_uses_last_window_above_threshold(self):
        engine = DecisionEngine(SR, vad_threshold=0.5)
        probs = [0.0] * 10 + [0.9] * 13 + [0.05] * 30  # 416 ms ses + sessizlik
        _feed(engine, probs)
        engine.begin(utt=1, onset_ms=320.0)
        self.assertEqual(engine.snapshot(750).voiced_ms, 13 * 32.0)
        self.assertEqual(engine.snapshot(300).voiced_ms, 288.0)  # 620'ye kadarki son sesli pencere sonu 608

    def test_due_windows_follow_audio_time(self):
        engine = DecisionEngine(SR)
        engine.begin(utt=1, onset_ms=0.0)
        _feed(engine, [0.9] * 10)  # 320 ms
        self.assertEqual(engine.due_windows(), [300.0])
        engine.snapshot(300)
        self.assertEqual(engine.due_windows(), [])
        _feed(engine, [0.9] * 15)  # 800 ms
        self.assertEqual(engine.due_windows(), [500.0, 750.0])

    def test_asr_only_used_if_given_before_window_and_not_from_future(self):
        engine = DecisionEngine(SR, asr_at_ms=(300, 550))
        _feed(engine, [0.9] * 30)
        engine.begin(utt=1, onset_ms=0.0)
        engine.mark_asr_scheduled(300)
        late = engine.snapshot(300)
        self.assertIsNone(late.asr)
        self.assertTrue(late.asr_late)

        a300 = AsrAttempt(300, "bir", 0.1, -0.3, 120.0, 1.0, 1.1)
        a550 = AsrAttempt(550, "bir iki", 0.1, -0.3, 130.0, 1.2, 1.3)
        engine.add_asr(a300)
        engine.add_asr(a550)
        snap500 = engine.snapshot(500)
        self.assertEqual(snap500.asr, a300, "550 ms'lik ses 500 ms penceresine sızmamalı")
        self.assertFalse(snap500.asr_late)
        self.assertEqual(engine.snapshot(750).asr, a550)

    def test_speech_end_snapshot_before_window(self):
        engine = DecisionEngine(SR)
        _feed(engine, [0.9] * 15)  # 480 ms
        engine.begin(utt=1, onset_ms=0.0)
        snap = engine.snapshot(750, trigger=TRIGGER_SPEECH_END)
        self.assertEqual((snap.trigger, snap.end_ms, snap.window_ms), ("speech_end", 480.0, 480.0))

    def test_audio_to_wall(self):
        engine = DecisionEngine(SR)
        _feed(engine, [0.0] * 3, t0=10.0)  # chunk sonları 32/64/96 ms, geliş 10.032/10.064/10.096
        self.assertAlmostEqual(engine.audio_to_wall(64.0), 10.064)
        self.assertAlmostEqual(engine.audio_to_wall(50.0), 10.050)
        self.assertIsNone(engine.audio_to_wall(200.0))


class TestDecisionConfigDefaults(unittest.TestCase):
    """Ortam değişkeni yokken karar ayarlarının varsayılanları."""

    def test_defaults(self):
        import os
        from unittest import mock

        import config

        names = (
            "DECISION_ASR_AT_MS",
            "BARGE_IN_MIN_DURATION_MS",
            "BARGE_IN_DECISION_WINDOW_MS",
            "BARGE_IN_DECISION_LEAD_MS",
            "DECISION_WINDOWS_MS",
        )
        env = {k: v for k, v in os.environ.items() if k not in names}
        with mock.patch.dict(os.environ, env, clear=True):
            settings = config._load()
        self.assertEqual(settings.decision_asr_at_ms, (300, 520))
        self.assertEqual(settings.barge_in_min_duration_ms, 600)
        self.assertEqual(settings.barge_in_decision_window_ms, 750)
        self.assertEqual(settings.barge_in_decision_lead_ms, 30)
        self.assertEqual(settings.decision_windows_ms, (300, 500, 750))


class TestDecisionLead(unittest.TestCase):
    """Pencere W, ses zamanı onset+W-lead'e ulaşınca değerlendirilir ve
    snapshot o ana kadarki sesi içerir; SPEECH_START'tan önceye düşen
    kesim SPEECH_START anına çekilir. window_ms nominal kalır."""

    def _engine(self):
        engine = DecisionEngine(SR, lead_ms=30)
        _feed(engine, [0.0] * 10 + [0.9] * 40)  # 50 x 32 ms = 1600 ms ses
        engine.begin(utt=1, onset_ms=320.0, start_ms=608.0)  # SPEECH_START onset+288
        return engine

    def test_cut_points(self):
        engine = self._engine()
        self.assertEqual([engine.cut_ms(w) for w in (300, 500, 750)], [608.0, 790.0, 1040.0])

    def test_snapshot_cut_at_lead_and_window_ms_nominal(self):
        engine = self._engine()
        snap = engine.snapshot(750)
        self.assertEqual((snap.window_ms, snap.end_ms), (750.0, 1040.0))
        self.assertEqual(len(snap.audio), int(720 * SR / 1000))
        self.assertTrue(all(e <= 1040.0 + 1e-6 for e, _ in snap.vad_probs))

    def test_window_before_speech_start_cut_at_speech_start(self):
        snap = self._engine().snapshot(300)
        self.assertEqual((snap.window_ms, snap.end_ms), (300.0, 608.0))

    def test_due_when_audio_reaches_cut(self):
        engine = DecisionEngine(SR, lead_ms=30)
        _feed(engine, [0.9] * 24)  # 768 ms
        engine.begin(utt=1, onset_ms=0.0, start_ms=288.0)
        self.assertEqual(engine.due_windows(), [300.0, 500.0, 750.0])  # 750 -> 720 <= 768


class TestVoicedIncludesOnsetWindow(unittest.TestCase):
    def test_first_window_starting_at_onset_is_counted(self):
        """onset = eşiği aşan ilk pencerenin BAŞI; o pencere (onset..onset+32)
        voiced_ms'e dahil: tek sesli pencere -> 32 ms, 13 pencere -> 416 ms."""
        for n_voiced, expected in ((1, 32.0), (13, 416.0)):
            engine = DecisionEngine(SR)
            _feed(engine, [0.0] * 10 + [0.9] * n_voiced + [0.0] * 30)
            engine.begin(utt=1, onset_ms=320.0)
            self.assertEqual(engine.snapshot(750).voiced_ms, expected)


class TestAsrReason(unittest.TestCase):
    """asr_late yalnızca PLANLANMIŞ bir deneme yetişmediyse; hiç
    planlanmadıysa asr_reason=not_scheduled ve asr_late=false."""

    def _engine(self):
        engine = DecisionEngine(SR)
        _feed(engine, [0.0] * 10 + [0.9] * 30)
        engine.begin(utt=1, onset_ms=320.0)
        return engine

    def test_not_scheduled(self):
        snap = self._engine().snapshot(750)
        self.assertEqual((snap.asr, snap.asr_late, snap.asr_reason), (None, False, "not_scheduled"))
        self.assertEqual(snap.summary()["asr_reason"], "not_scheduled")

    def test_scheduled_but_not_ready_is_late(self):
        engine = self._engine()
        engine.mark_asr_scheduled(300)
        snap = engine.snapshot(750)
        self.assertEqual((snap.asr, snap.asr_late, snap.asr_reason), (None, True, "late"))

    def test_ready_has_no_reason(self):
        engine = self._engine()
        engine.mark_asr_scheduled(300)
        engine.add_asr(AsrAttempt(300, "dur", 0.1, -0.3, 100.0, 100.0, 100.1))
        snap = engine.snapshot(750)
        self.assertEqual((snap.asr.text, snap.asr_late, snap.asr_reason), ("dur", False, None))


class TestAsrReadyAtWindowMoment(unittest.TestCase):
    """ASR sonucu, pencerenin duvar saati anında BİTMİŞSE kullanılır; ana
    döngü pencereyi geç değerlendirse bile sonradan biten sonuç sızmaz."""

    def test_result_finished_after_window_wall_time_is_not_used(self):
        engine = DecisionEngine(SR)
        _feed(engine, [0.0] * 10 + [0.9] * 30)  # t0=100 s; ms m -> 100 + m/1000
        engine.begin(utt=1, onset_ms=320.0)
        window_wall = engine.audio_to_wall(320.0 + 500.0)
        self.assertAlmostEqual(window_wall, 100.82, places=6)
        late = AsrAttempt(300, "geç", 0.1, -0.3, 200.0, window_wall - 0.2, window_wall + 0.01)
        engine.add_asr(late)  # ana döngü sonucu pencereden ÖNCE topladı
        snap = engine.snapshot(500)
        self.assertIsNone(snap.asr, "pencere anından sonra biten ASR snapshot'a girdi")
        self.assertTrue(snap.asr_late)

    def test_result_finished_before_window_wall_time_is_used(self):
        engine = DecisionEngine(SR)
        _feed(engine, [0.0] * 10 + [0.9] * 30)
        engine.begin(utt=1, onset_ms=320.0)
        window_wall = engine.audio_to_wall(320.0 + 500.0)
        ok = AsrAttempt(300, "zamanında", 0.1, -0.3, 200.0, window_wall - 0.2, window_wall - 0.01)
        engine.add_asr(ok)
        snap = engine.snapshot(500)
        self.assertEqual(snap.asr.text, "zamanında")
        self.assertFalse(snap.asr_late)


class TestDurationStrategy(unittest.TestCase):
    """Y2: 750 ms karar penceresinde voiced_ms >= 600 ise INTERRUPT."""

    def _decide(self, voiced_windows: int) -> tuple:
        from modules.strategies import DurationStrategy

        engine = DecisionEngine(SR)
        probs = [0.0] * 10 + [0.9] * voiced_windows + [0.05] * 40
        _feed(engine, probs)
        engine.begin(utt=1, onset_ms=320.0)
        snap = engine.snapshot(750)
        return DurationStrategy(min_duration_ms=600).on_window(snap), snap.voiced_ms

    def test_400ms_then_silence_is_ignored(self):
        decision, voiced = self._decide(voiced_windows=13)  # 416 ms
        self.assertEqual((decision, voiced), ("IGNORE", 416.0))

    def test_900ms_is_interrupt(self):
        decision, voiced = self._decide(voiced_windows=29)  # 928 ms; 750'lik pencerede 750
        self.assertEqual((decision, voiced), ("INTERRUPT", 736.0))

    def test_registered_and_does_not_cut_at_speech_start(self):
        from modules.strategies import create_strategy

        strategy = create_strategy("duration")
        self.assertEqual(strategy.name, "duration")
        self.assertEqual(strategy.on_user_speech_start(), "WAIT")


if __name__ == "__main__":
    unittest.main()
