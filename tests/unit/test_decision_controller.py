"""
Karar pencereleri + Controller entegrasyonu için donanımsız testler.
Gerçek VAD durum makinesi sahte (önceden yazılmış) olasılıklarla, sahte
mikrofon gerçek zamanlı (20 ms) chunk'larla çalışır; asistan sesi sahte
hoparlörde "çalar".

Çalıştırma (repo kökünden):
    python -m unittest discover -s tests/unit -v
"""

import contextlib
import io
import math
import tempfile
import time
import unittest
from pathlib import Path

from _fakes import FakeASR, Harness, ScriptedMic
from modules.controller import LISTEN, PHASE_LISTEN, PHASE_SPEAK, PHASE_THINKING, SPEAK
from modules.strategies import DurationStrategy, VadOnlyStrategy
from modules.vad import VAD

WINDOW_MS = 32.0


class ProbVAD(VAD):
    """Gerçek VAD durum makinesi; model olasılıkları önceden yazılmış."""

    def __init__(self, probabilities):
        super().__init__(threshold=0.5, min_speech_ms=250, min_silence_ms=500)
        self._probs = list(probabilities)

    def _run_model(self, window):
        return self._probs.pop(0) if self._probs else 0.0


def _probs(silence_before: int, speech: int, silence_after: int) -> list:
    return [0.02] * silence_before + [0.95] * speech + [0.02] * silence_after


def _n_chunks(n_windows: int) -> int:
    return math.ceil(n_windows * 512 / 320)


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)
        self.harnesses = []

    def tearDown(self):
        for h in self.harnesses:
            h.close()
        self._tmp.cleanup()

    def make(self, **kwargs) -> Harness:
        h = Harness(self.tmpdir, **kwargs)
        self.harnesses.append(h)
        return h

    def speak_then_run(self, h: Harness, probs: list) -> list:
        """Önce asistanı konuşturur (SPEAK), sonra kullanıcı sesini
        gerçek zamanlı run() döngüsünden geçirir. Log kayıtlarını döner."""
        h.c._handle_speech_start()
        h.c._handle_speech_end()
        self.assertTrue(h.wait_for(lambda: h.state() == SPEAK, timeout=3.0), "asistan konuşmaya başlamadı")
        h.mic.n_chunks = _n_chunks(len(probs))
        with contextlib.redirect_stdout(io.StringIO()):
            h.c.run()
        return h.log_records()

    @staticmethod
    def events(records, name):
        return [r for r in records if r["event"] == name]


class TestDurationInController(_Case):
    def test_short_speech_is_ignored_without_cutting_or_new_turn(self):
        probs = _probs(10, 13, 45)  # ~416 ms ses + sessizlik
        h = self.make(
            strategy=DurationStrategy(min_duration_ms=600),
            mic=ScriptedMic(0),
            vad=ProbVAD(probs),
            asr=FakeASR(texts=("birinci", "hı hı")),
            llm_kwargs={"sentences": ("Uzun bir cevap cümlesi.",)},
            tts_kwargs={"audio_s": 5.0},
        )
        records = self.speak_then_run(h, probs)

        windows = self.events(records, "decision_window")
        self.assertEqual([w["window_ms"] for w in windows], [300.0, 500.0, 750.0])
        self.assertEqual([w["selected"] for w in windows], [False, False, True])
        # Gerçek kesim: onset+W-30; 300'ünki SPEECH_START'tan önceye düştüğü için SPEECH_START anı.
        start = [r for r in self.events(records, "vad_event") if r["kind"] == "SPEECH_START"][-1]
        self.assertEqual(
            [w["end_ms"] for w in windows],
            [start["audio_ms"], start["onset_ms"] + 470.0, start["onset_ms"] + 720.0],
        )
        decisions = self.events(records, "decision")
        self.assertEqual(len(decisions), 1)
        self.assertEqual((decisions[0]["decision"], decisions[0]["window_ms"]), ("IGNORE", 750.0))
        self.assertEqual(self.events(records, "interrupt"), [], "IGNORE'da asistan kesildi")
        self.assertEqual(len(h.llm.calls), 1, "IGNORE edilen konuşma yeni tur açtı")
        self.assertEqual(len(self.events(records, "asr_final")), 1, "yok sayılan konuşma için final ASR çalıştı")
        self.assertEqual(h.asr.partials_enabled[-1], False, "SPEAK konuşmasında serbest partial döngüsü kapalı olmalı")
        # windows_in_time snapshot ile aynı kural: 300 penceresinin kesimi
        # SPEECH_START'ta (onset+288) -> 300'deki deneme ona ait değil.
        attempts = {r["at_ms"]: r["windows_in_time"] for r in self.events(records, "decision_asr")}
        self.assertEqual(attempts[300.0], {"500": True, "750": True})
        self.assertEqual(attempts[520.0], {"750": True})

    def test_long_speech_interrupts_and_slow_asr_does_not_delay_decision(self):
        probs = _probs(10, 29, 60)  # ~928 ms ses
        asr = FakeASR(texts=("birinci", "dur bir saniye"), decision_delay_s=2.0)
        h = self.make(
            strategy=DurationStrategy(min_duration_ms=600),
            mic=ScriptedMic(0),
            vad=ProbVAD(probs),
            asr=asr,
            llm_kwargs={"sentences": ("Uzun bir cevap cümlesi.",)},
            tts_kwargs={"audio_s": 5.0},
        )
        records = self.speak_then_run(h, probs)

        decisions = self.events(records, "decision")
        self.assertEqual(len(decisions), 1)
        d = decisions[0]
        self.assertEqual((d["decision"], d["window_ms"], d["asr_late"]), ("INTERRUPT", 750.0, True))
        self.assertLess(d["decision_latency_ms"], 1200.0, "yavaş ASR kararı bekletti")
        self.assertEqual(len(self.events(records, "interrupt")), 1)
        self.assertEqual(self.events(records, "interrupt")[0]["phase"], PHASE_SPEAK)
        # 520'deki deneme, 300'deki (2 sn süren) tiny sürerken meşgul.
        self.assertEqual([r["at_ms"] for r in self.events(records, "asr_busy")], [520.0])
        # Karar verilen konuşma "ASR yetişti" sayımına girer (hiçbiri yetişmedi).
        # 300 penceresi SPEECH_START'ta (onset+288) kesilir: 300'deki tiny ona ait değil.
        self.assertEqual(self.events(records, "session_end")[0]["asr_in_time"], {"500": [0, 1], "750": [0, 1]})
        # Konuşma normal tura döndü: final ASR + ikinci LLM çağrısı.
        self.assertEqual(len(h.llm.calls), 2)
        self.assertEqual(h.llm.calls[1][-1], {"role": "user", "content": "dur bir saniye"})


class TestNoDecisionAsrAfterDecision(_Case):
    def test_vad_only_schedules_no_tiny_and_windows_say_not_scheduled(self):
        """Y1 kararı SPEECH_START'ta verir: hiç karar tiny'si planlanmaz;
        pencereler akustik/bağlam loglarıyla devam eder, ASR'sız kalanlar
        asr_reason=not_scheduled, asr_late=false ve ASR-yetişti sayımına girmez."""
        probs = _probs(10, 29, 60)
        h = self.make(
            strategy=VadOnlyStrategy(),
            mic=ScriptedMic(0),
            vad=ProbVAD(probs),
            asr=FakeASR(texts=("birinci", "dur bir saniye")),
            llm_kwargs={"sentences": ("Uzun bir cevap cümlesi.",)},
            tts_kwargs={"audio_s": 5.0},
        )
        records = self.speak_then_run(h, probs)

        self.assertEqual(len(self.events(records, "interrupt")), 1)
        self.assertEqual(h.asr.decision_calls, [], "Y1'de karar tiny'si çalıştı")
        self.assertEqual(self.events(records, "decision_asr"), [])
        windows = self.events(records, "decision_window")
        self.assertEqual([w["window_ms"] for w in windows], [300.0, 500.0, 750.0])
        # 300'ün kesimi (SPEECH_START, onset+288) ilk ASR anından (300) önce: not_due.
        reasons = ["not_due", "not_scheduled", "not_scheduled"]
        for w, reason in zip(windows, reasons):
            self.assertEqual((w["asr_text"], w["asr_late"], w["asr_reason"]), (None, False, reason))
            self.assertGreater(w["voiced_ms"], 0.0)
            self.assertIn("context", w)
        self.assertEqual(self.events(records, "session_end")[0]["asr_in_time"], {})


class _BigChunkMic(ScriptedMic):
    """100 ms'lik chunk'lar: bir chunk hem süresi dolan pencereyi hem de
    VAD olayını (SPEECH_END) taşıyabilir."""

    def __init__(self, n_chunks):
        super().__init__(n_chunks, pace_s=0.1)

    def chunk_for(self, i):
        import numpy as np

        return np.zeros(1600, dtype=np.float32)


class TestWindowAndVadEventInSameChunk(_Case):
    def test_window_before_speech_end_in_same_chunk_is_evaluated_first(self):
        # onset 352 ms, 9 pencere (288 ms) ses -> SPEECH_END 1184 ms; 750
        # penceresinin sonu 1102 ms: ikisi de 1100-1200 ms chunk'ında.
        probs = _probs(11, 9, 30)
        h = self.make(
            strategy=DurationStrategy(min_duration_ms=600),
            mic=_BigChunkMic(0),
            vad=ProbVAD(probs),
            asr=FakeASR(texts=("birinci", "hı hı")),
            llm_kwargs={"sentences": ("Uzun bir cevap cümlesi.",)},
            tts_kwargs={"audio_s": 6.0},
        )
        h.c._handle_speech_start()
        h.c._handle_speech_end()
        self.assertTrue(h.wait_for(lambda: h.state() == SPEAK, timeout=3.0))
        h.mic.n_chunks = math.ceil(len(probs) * 512 / 1600)
        with contextlib.redirect_stdout(io.StringIO()):
            h.c.run()
        records = h.log_records()

        end = [r for r in self.events(records, "vad_event") if r["kind"] == "SPEECH_END"][-1]
        onset = [r for r in self.events(records, "vad_event") if r["kind"] == "SPEECH_START"][-1]["onset_ms"]
        self.assertEqual(
            (math.ceil(end["audio_ms"] / 100), math.ceil((onset + 750) / 100)),
            (12, 12),
            "senaryo: pencere ve SPEECH_END aynı chunk'ta değil",
        )
        windows = self.events(records, "decision_window")
        self.assertEqual(
            [(w["window_ms"], w["trigger"]) for w in windows],
            [(300.0, "window"), (500.0, "window"), (750.0, "window")],
            "750 ms penceresi SPEECH_END yüzünden kayboldu",
        )
        decision = self.events(records, "decision")[-1]
        self.assertEqual((decision["decision"], decision["source"], decision["window_ms"]), ("IGNORE", "window", 750.0))
        self.assertEqual(self.events(records, "interrupt"), [])


class TestDecisionSummary(_Case):
    def test_latency_stats_only_from_speak_strategy_decisions(self):
        """Medyan/%95 yalnızca SPEAK'teki strateji kararlarından; pre_audio
        iptalleri ayrı sayılır."""
        h = self.make(strategy=DurationStrategy())
        h.c._decision_stats = [
            {"utt": 1, "decision": "INTERRUPT", "source": "window", "phase": "speak", "latency_ms": 800.0, "compute_ms": 0.2},
            {"utt": 2, "decision": "IGNORE", "source": "window", "phase": "speak", "latency_ms": 900.0, "compute_ms": 0.2},
            {"utt": 3, "decision": "INTERRUPT", "source": "pre_audio", "phase": "thinking", "latency_ms": 300.0, "compute_ms": None},
        ]
        summary = h.c._decision_summary()
        self.assertEqual(summary["decision_latency_median_ms"], 850.0, "pre_audio gecikmesi medyana karıştı")
        self.assertEqual(summary["decision_latency_p95_ms"], 900.0)
        self.assertEqual(summary["pre_audio_interrupts"], 1)
        self.assertEqual(summary["pre_audio_latency_median_ms"], 300.0)


class TestDecisionAsrLoggedOnShutdown(_Case):
    def test_active_utterance_attempts_are_logged_at_shutdown(self):
        """Ctrl+C anında süren (SPEECH_END'i gelmemiş) konuşmanın karar ASR
        denemeleri de session_end'den önce loglanır."""
        probs = [0.02] * 10 + [0.95] * 40  # konuşma oturum bitene kadar sürüyor
        h = self.make(
            strategy=DurationStrategy(min_duration_ms=600),
            mic=ScriptedMic(0),
            vad=ProbVAD(probs),
            asr=FakeASR(texts=("birinci",), decision_delay_s=0.02),
            llm_kwargs={"sentences": ("Uzun bir cevap cümlesi.",)},
            tts_kwargs={"audio_s": 5.0},
        )
        records = self.speak_then_run(h, probs)
        self.assertEqual([r for r in self.events(records, "vad_event") if r["kind"] == "SPEECH_END"], [])
        attempts = self.events(records, "decision_asr")
        self.assertEqual(sorted(r["at_ms"] for r in attempts), [300.0, 520.0], "kapanışta decision_asr yazılmadı")
        names = [r["event"] for r in records]
        self.assertLess(max(i for i, n in enumerate(names) if n == "decision_asr"), names.index("session_end"))


class TestContextSameTurnOnly(_Case):
    """prev_sentence yalnızca asistanın AYNI turunda tamamlanan önceki cümle."""

    def test_first_sentence_of_new_turn_has_no_prev_from_previous_turn(self):
        h = self.make(
            strategy=DurationStrategy(),
            asr=FakeASR(texts=("birinci", "ikinci")),
            llm_kwargs={"sentences": ("Hangi gün uygun?",)},
            tts_kwargs={"audio_s": 0.2},
        )
        h.c._utt_id += 1  # run()'daki gibi her konuşma yeni numara
        h.c._handle_speech_start()
        h.c._handle_speech_end()  # tur 1: soru ile biter
        self.assertTrue(h.wait_for(lambda: h.c._turns and h.c._turns[0]["end_s"] is not None, timeout=3.0))
        h.llm.sentences = ("Lütfen adınızı ve soyadınızı belirtin.",)
        h.tts.audio_s = 3.0
        h.c._utt_id += 1
        h.c._handle_speech_start()
        h.c._handle_speech_end()  # kullanıcı -> tur 2
        self.assertTrue(h.wait_for(lambda: len(h.c._segments) == 2, timeout=3.0))
        t = h.c._segments[1]["start_s"] + 1.5  # tur 2'nin ilk cümlesinde araya girme
        ctx = h.c._context_at(t)
        self.assertEqual(ctx.current_spoken, "Lütfen adınızı")
        self.assertIsNone(ctx.prev_sentence, "önceki turun sorusu bağlama taşındı")
        self.assertFalse(ctx.prev_is_question)

    def test_second_sentence_of_same_turn_keeps_prev(self):
        h = self.make(
            strategy=DurationStrategy(),
            llm_kwargs={"sentences": ("Hangi gün uygun?", "Saat kaçta gelirsiniz.")},
            tts_kwargs={"audio_s": 0.3},
        )
        h.c._handle_speech_start()
        h.c._handle_speech_end()
        self.assertTrue(h.wait_for(lambda: len(h.c._segments) == 2, timeout=3.0))
        ctx = h.c._context_at(h.c._segments[1]["start_s"] + 0.1)
        self.assertEqual((ctx.prev_sentence, ctx.prev_is_question), ("Hangi gün uygun?", True))


class TestTimelineLogged(_Case):
    def test_log_carries_live_timeline(self):
        """tts_start/tts_end/turn_timeline/interrupt, canlı zaman çizelgesindeki
        (_segments/_turns) zamanların AYNISINI log saatinde taşır (çevrimdışı
        tekrar bu alanlardan bağlam kurar)."""
        h = self.make(
            strategy=VadOnlyStrategy(),
            asr=FakeASR(texts=("birinci", "ikinci")),
            llm_kwargs={"sentences": ("Bir iki.", "Üç dört beş.")},
            tts_kwargs={"audio_s": 0.15},
        )
        h.c._utt_id += 1
        h.c._handle_speech_start()
        h.c._handle_speech_end()
        self.assertTrue(h.wait_for(lambda: h.c._turns[0]["end_s"] is not None, timeout=3.0))
        h.c._utt_id += 1
        h.c._handle_speech_start()
        h.c._handle_speech_end()
        self.assertTrue(h.wait_for(lambda: len(h.c._segments) == 3, timeout=3.0))
        h.c._utt_id += 1
        h.c._handle_speech_start()  # vad_only: ikinci turun ilk cümlesinde kesinti
        self.assertTrue(h.wait_for(lambda: h.c._turns[1]["end_s"] is not None, timeout=3.0))
        h.join_workers()
        self.assertTrue(h.wait_for(lambda: len(self.events(h.log_records(), "turn_timeline")) == 2, timeout=3.0))
        records = h.log_records()
        el = h.c.logger.elapsed
        starts = self.events(records, "tts_start")
        ends = self.events(records, "tts_end")
        self.assertEqual(len(starts), 3)
        for seg, st, en in zip(h.c._segments, starts, ends):
            self.assertEqual(st["utt"], seg["turn"])
            self.assertEqual(st["sound_start_s"], el(seg["start_s"]))
            self.assertAlmostEqual(st["duration_ms"], seg["duration_ms"], places=3)
            self.assertAlmostEqual(en["played_ms"] / 1000.0, seg["end_s"] - seg["start_s"], places=3)
            self.assertEqual(en["completed"], seg["completed"])
        self.assertEqual([e["completed"] for e in ends], [True, True, False])
        for turn, tl in zip(h.c._turns, self.events(records, "turn_timeline")):
            self.assertEqual((tl["utt"], tl["start_s"], tl["end_s"]), (turn["id"], el(turn["start_s"]), el(turn["end_s"])))
        interrupt = self.events(records, "interrupt")[0]
        self.assertEqual(interrupt["interrupt_at_s"], el(h.c._turns[1]["end_s"]))


class TestStaleSoundStart(_Case):
    def test_sound_start_timeout_does_not_reuse_previous_turn_sound(self):
        """Yeni cümlenin sesi 0.5 sn'de başlamazsa önceki turun last_sound_at'i
        cümle başlangıcı olarak KULLANILMAZ; turdaki onset THINKING kalır."""
        h = self.make(
            strategy=DurationStrategy(),
            asr=FakeASR(texts=("birinci", "ikinci")),
            llm_kwargs={"sentences": ("Bir.",)},
            tts_kwargs={"audio_s": 0.1},
        )
        h.c._utt_id += 1
        h.c._handle_speech_start()
        h.c._handle_speech_end()
        self.assertTrue(h.wait_for(lambda: h.c._turns and h.c._turns[0]["end_s"] is not None, timeout=3.0))
        h.speaker.sound_delay_s = 1.5  # ikinci turun sesi geç başlıyor
        h.c._utt_id += 1
        h.c._handle_speech_start()
        h.c._handle_speech_end()
        self.assertTrue(h.wait_for(lambda: len(h.c._segments) == 2, timeout=3.0))
        turn2 = h.c._turns[-1]
        seg2 = h.c._segments[-1]
        self.assertGreaterEqual(seg2["start_s"], turn2["start_s"], "önceki turun ses başlangıcı kullanıldı")
        self.assertEqual(h.c._assistant_phase_at(turn2["start_s"] + 0.05), PHASE_THINKING)


class TestPreAudioNotCountedAsSpeak(_Case):
    def test_pre_audio_cancel_while_state_speak_is_not_a_speak_interrupt(self):
        """Onset asistan sesinden önce (pre_audio) ama SPEECH_START işlendiğinde
        durum SPEAK: kesinti SPEAK/barge-in sayımına ve gecikmesine girmez."""
        h = self.make(
            strategy=DurationStrategy(),
            llm_kwargs={"sentences": ("Uzun bir cevap cümlesi.",)},
            tts_kwargs={"audio_s": 3.0},
        )
        h.c._utt_id += 1
        h.c._handle_speech_start()
        h.c._handle_speech_end()
        self.assertTrue(h.wait_for(lambda: h.state() == SPEAK and h.c._segments, timeout=3.0))
        onset = h.c._segments[0]["start_s"] - 0.005  # sesten hemen önce
        h.c._utt_id += 1
        h.c._handle_speech_start(onset_wall=onset)
        self.assertEqual(self.events(h.log_records(), "barge_in_decision")[-1]["hook"], "pre_audio")
        self.assertEqual(h.c._interrupt_counts_by_state.get(SPEAK, 0), 0, "pre_audio SPEAK kesintisi sayıldı")
        self.assertEqual(h.c._interrupt_counts_by_state.get("THINKING", 0), 1)
        self.assertEqual(h.c._interrupt_latencies_ms, [])
        interrupt = self.events(h.log_records(), "interrupt")[-1]
        self.assertEqual((interrupt["state"], interrupt["counted_as"]), ("SPEAK", "THINKING"))


class TestAssistantFinishedBeforeDecision(_Case):
    def test_assistant_stops_before_window_becomes_normal_turn(self):
        probs = _probs(3, 29, 70)
        h = self.make(
            strategy=DurationStrategy(min_duration_ms=600),
            mic=ScriptedMic(0),
            vad=ProbVAD(probs),
            asr=FakeASR(texts=("birinci", "ikinci")),
            llm_kwargs={"sentences": ("Kısa.",)},
            tts_kwargs={"audio_s": 0.6},
        )
        records = self.speak_then_run(h, probs)

        self.assertEqual(len(self.events(records, "assistant_finished")), 1)
        self.assertEqual(self.events(records, "decision"), [], "asistan sustuktan sonra karar sayıldı")
        self.assertEqual(self.events(records, "interrupt"), [])
        # Karar verilmeyen konuşma "ASR yetişti" sayımına girmez.
        self.assertTrue(any(w["asr_reason"] in (None, "late") for w in self.events(records, "decision_window")))
        self.assertEqual(self.events(records, "session_end")[0]["asr_in_time"], {})
        self.assertEqual(len(h.llm.calls), 2, "konuşma normal tura dönmedi")
        self.assertEqual(h.llm.calls[1][-1], {"role": "user", "content": "ikinci"})


class TestOnsetPhaseBoundary(_Case):
    """Asistan sesinden hemen ÖNCE başlayan konuşma her stratejide hemen
    iptal eder; hemen SONRA başlayan konuşmada strateji uygulanır."""

    def _harness_with_audio_started(self, strategy):
        h = self.make(
            strategy=strategy,
            asr=FakeASR(texts=("birinci", "ikinci")),
            llm_kwargs={"sentences": ("Uzun bir cevap cümlesi.",)},
            tts_kwargs={"audio_s": 3.0},
        )
        h.c._handle_speech_start()
        h.c._handle_speech_end()
        self.assertTrue(h.wait_for(lambda: len(h.c._segments) == 1, timeout=3.0), "asistan sesi başlamadı")
        return h, h.c._segments[0]["start_s"]

    def test_phase_boundaries(self):
        h, audio_start = self._harness_with_audio_started(DurationStrategy())
        turn_start = h.c._turns[0]["start_s"]
        self.assertEqual(h.c._assistant_phase_at(turn_start - 0.010), PHASE_LISTEN)
        self.assertEqual(h.c._assistant_phase_at(audio_start - 0.001), PHASE_THINKING)
        self.assertEqual(h.c._assistant_phase_at(audio_start + 0.001), PHASE_SPEAK)

    def test_onset_just_before_audio_interrupts_immediately_for_every_strategy(self):
        for strategy in (DurationStrategy(), VadOnlyStrategy()):
            with self.subTest(strategy=strategy.name):
                h, audio_start = self._harness_with_audio_started(strategy)
                h.c._handle_speech_start(onset_wall=audio_start - 0.010)
                self.assertEqual(h.state(), LISTEN, f"{strategy.name}: ses öncesi konuşma hemen kesmedi")
                records = h.log_records()
                decision = self.events(records, "barge_in_decision")[-1]
                self.assertEqual((decision["hook"], decision["decision"]), ("pre_audio", "INTERRUPT"))
                self.assertEqual(self.events(records, "interrupt")[-1]["phase"], PHASE_THINKING)

    def test_onset_just_after_audio_uses_strategy(self):
        h, audio_start = self._harness_with_audio_started(DurationStrategy())
        h.c._handle_speech_start(onset_wall=audio_start + 0.010)
        self.assertEqual(h.state(), SPEAK, "duration SPEAK'te konuşma başlar başlamaz kesmemeli")
        decision = self.events(h.log_records(), "barge_in_decision")[-1]
        self.assertEqual((decision["hook"], decision["decision"], decision["phase"]), ("on_user_speech_start", "WAIT", PHASE_SPEAK))

        h2, audio_start2 = self._harness_with_audio_started(VadOnlyStrategy())
        h2.c._handle_speech_start(onset_wall=audio_start2 + 0.010)
        self.assertEqual(h2.state(), LISTEN, "Y1 SPEAK'te konuşma başlayınca hemen kesmeli")

    def test_gap_between_sentences_counts_as_speak(self):
        h = self.make(
            strategy=DurationStrategy(),
            llm_kwargs={"sentences": ("Bir.", "İki.")},
            tts_kwargs={"audio_s": 0.1, "delay_s": 0.3},  # cümleler arasında ~300 ms sentez boşluğu
        )
        h.c._handle_speech_start()
        h.c._handle_speech_end()
        self.assertTrue(h.wait_for(lambda: any(s["end_s"] for s in h.c._segments), timeout=3.0))
        gap_t = h.c._segments[0]["end_s"] + 0.05
        time.sleep(max(0.0, gap_t - time.perf_counter()) + 0.01)
        self.assertEqual(h.c._assistant_phase_at(gap_t), PHASE_SPEAK)


class TestAssistantFinishedBeforeSpeechStart(_Case):
    """Onset asistan konuşurken (ya da düşünürken) ama SPEECH_START (~290 ms
    sonra) geldiğinde asistan zaten susmuşsa: karar sayılmaz,
    assistant_finished loglanır, konuşma normal tur olur."""

    def test_vad_only_onset_in_speech_but_assistant_done(self):
        h = self.make(
            strategy=VadOnlyStrategy(),
            asr=FakeASR(texts=("birinci", "ikinci")),
            llm_kwargs={"sentences": ("Kısa.",)},
            tts_kwargs={"audio_s": 0.2},
        )
        h.c._handle_speech_start()
        h.c._handle_speech_end()
        self.assertTrue(h.wait_for(lambda: h.c._turns and h.c._turns[0]["end_s"] is not None, timeout=3.0))
        self.assertEqual(h.state(), LISTEN)
        onset = h.c._segments[0]["start_s"] + 0.05  # asistan sesi çalarken
        self.assertEqual(h.c._assistant_phase_at(onset), PHASE_SPEAK)
        h.c._handle_speech_start(onset_wall=onset)
        records = h.log_records()
        self.assertEqual(self.events(records, "decision"), [], "asistan susmuşken karar sayıldı")
        self.assertEqual(len(self.events(records, "assistant_finished")), 1)
        self.assertEqual(self.events(records, "interrupt_skipped"), [])
        self.assertEqual(h.c._decision_stats, [])

    def test_pre_audio_onset_but_turn_already_ended(self):
        h = self.make(
            strategy=DurationStrategy(),
            asr=FakeASR(texts=("", "ikinci"), final_delay_s=0.1),
        )
        h.c._handle_speech_start()
        h.c._handle_speech_end()
        self.assertTrue(h.wait_for(lambda: h.c._turns and h.c._turns[0]["end_s"] is not None, timeout=3.0))
        self.assertEqual(h.state(), LISTEN)
        turn = h.c._turns[0]
        # Asistan sesi hiç başlamadı (boş metin): onset tur içinde -> THINKING fazı.
        onset = (turn["start_s"] + turn["end_s"]) / 2
        self.assertEqual(h.c._assistant_phase_at(onset), PHASE_THINKING)
        h.c._handle_speech_start(onset_wall=onset)
        records = h.log_records()
        self.assertEqual(self.events(records, "decision"), [], "asistan susmuşken pre_audio kararı sayıldı")
        self.assertEqual(len(self.events(records, "assistant_finished")), 1)


class TestSegmentClosedOnWorkerError(_Case):
    def test_speaker_wait_error_does_not_leave_assistant_speaking_forever(self):
        """Worker speaker.wait() içinde hata verirse (worker_error) açık
        kalan cümle, sonraki konuşmaları SPEAK fazında saydırmaz."""
        h = self.make(
            strategy=DurationStrategy(),
            llm_kwargs={"sentences": ("Uzun bir cevap cümlesi.",)},
            tts_kwargs={"audio_s": 0.3},
        )

        def broken_wait():
            raise OSError("hoparlör gitti")

        h.speaker.wait = broken_wait
        h.c._handle_speech_start()
        h.c._handle_speech_end()
        self.assertTrue(h.wait_for(lambda: h.c._turns and h.c._turns[0]["end_s"] is not None, timeout=3.0))
        self.assertEqual(len(self.events(h.log_records(), "worker_error")), 1)
        time.sleep(0.5)  # cümlenin süresi de geçti
        self.assertEqual(h.c._assistant_phase_at(time.perf_counter()), PHASE_LISTEN, "asistan hep konuşuyor sayılıyor")


class TestTurnStartOnAudioClock(_Case):
    """Tur başlangıcı ve onset aynı saatte (chunk geliş zamanı) ölçülür;
    ana döngü gecikse de THINKING'de başlayan konuşma LISTEN sayılmaz."""

    def test_turn_start_uses_arrival_time_of_speech_end_chunk(self):
        import types

        import numpy as np

        h = self.make(strategy=DurationStrategy(), asr=FakeASR(texts=("birinci",), final_delay_s=0.5))
        for i in range(50):  # 50 x 20 ms; chunk i, t=200.0 + i*0.02'de geldi
            h.c.engine.push_audio(np.zeros(320, dtype=np.float32), arrival_s=200.0 + i * 0.02)
        h.c._handle_speech_start()
        h.c._handle_speech_end(types.SimpleNamespace(kind="SPEECH_END", timestamp_ms=600.0))
        self.assertAlmostEqual(h.c._turns[-1]["start_s"], h.c.engine.audio_to_wall(600.0), places=6)

    def test_onset_before_lagging_turn_start_while_thinking_interrupts(self):
        h = self.make(strategy=DurationStrategy(), asr=FakeASR(texts=("birinci", "ikinci"), final_delay_s=1.0))
        h.c._handle_speech_start()
        h.c._handle_speech_end()
        self.assertEqual(h.state(), "THINKING")
        # Ana döngü SPEECH_END'i geç işledi: onset (geliş saatiyle) tur
        # başlangıcından önce görünüyor ama asistan hâlâ düşünüyor.
        onset = h.c._turns[-1]["start_s"] - 0.05
        h.c._handle_speech_start(onset_wall=onset)
        self.assertEqual(h.state(), LISTEN, "THINKING'de başlayan konuşma hemen kesmedi")
        decision = self.events(h.log_records(), "barge_in_decision")[-1]
        self.assertEqual((decision["hook"], decision["decision"]), ("pre_audio", "INTERRUPT"))


if __name__ == "__main__":
    unittest.main()
