"""
Controller FSM'inin donanımsız testleri (mikrofon, hoparlör, whisper,
Ollama ve piper sahte nesnelerle değiştirilir; bkz. _fakes.py).

Çalıştırma (repo kökünden):
    python -m unittest discover -s tests/unit -v
"""

import contextlib
import io
import tempfile
import threading
import time
import unittest
from pathlib import Path

from _fakes import (
    FakeASR,
    Harness,
    IgnoreStrategy,
    ScriptedMic,
    ScriptedVAD,
    WaitStrategy,
)
from modules.controller import LISTEN, SPEAK, THINKING


class _TmpDirCase(unittest.TestCase):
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


class _ProbingLock:
    """Controller'ın _playback_lock'unu saran test kilidi. İzlenen thread
    acquire() çağırdığında önce kilidin o an BOŞ olup olmadığını
    bloklamadan yoklar (would_block / got_immediately), sonra bunu
    attempted Event'iyle bildirir ve gerekirse gerçekten bekler. Böylece
    test, araya giren thread'in kilidi almayı DENEDİĞİNİ ve o anda kilidin
    tutulup tutulmadığını zamanlamaya bakmadan bilir."""

    def __init__(self, inner):
        self._inner = inner
        self.watch_ident = None
        self.attempted = threading.Event()
        self.would_block = False
        self.got_immediately = False

    def acquire(self, blocking=True, timeout=-1):
        if self.watch_ident is not None and threading.get_ident() == self.watch_ident and not self.attempted.is_set():
            if self._inner.acquire(blocking=False):
                self.got_immediately = True
                self.attempted.set()
                return True
            self.would_block = True
            self.attempted.set()
        return self._inner.acquire(blocking, timeout)

    def release(self):
        self._inner.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
        return False


class _SignalingASR(FakeASR):
    """final transcribe'a GİRİLDİĞİNİ Event ile bildiren FakeASR."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.final_started = threading.Event()

    def transcribe_final(self, audio, utt_index):
        self.final_started.set()
        return super().transcribe_final(audio, utt_index)


def _start_turn(h: Harness) -> None:
    """LISTEN'da kullanıcı konuşup sustu: yeni tur başlar."""
    h.c._handle_speech_start()
    h.c._handle_speech_end()


class TestInterruptRace(_TmpDirCase):
    """(a): kesinti, ilk cümlenin sesinin başladığı ana denk gelse de
    durum takılmaz (zamanlama taraması)."""

    REPEATS = 60

    def _run_once(self, delay_s: float):
        h = self.make()
        _start_turn(h)
        time.sleep(delay_s)
        main_ident = threading.get_ident()
        h.c._handle_speech_start()  # vad_only: THINKING/SPEAK'te hemen keser
        h.join_workers()
        settled = h.wait_for(lambda: h.state() == LISTEN, timeout=1.0)
        stops = [e for e in h.speaker.events if e[0] == "stop" and e[2] == main_ident]
        plays_after = [e for e in h.speaker.plays() if stops and e[1] > stops[0][1]]
        state = h.state()
        h.close()
        return settled, state, len(plays_after)

    def _delays(self):
        # 0 .. ~30 ms arası, 0.5 ms adımlarla: LLM (5 ms) + TTS (5 ms) +
        # sesin başlaması (8 ms) penceresini tarar.
        return [(i % 60) * 0.0005 for i in range(self.REPEATS)]

    def test_a_state_not_stuck_when_interrupt_hits_first_sentence(self):
        stuck = []
        for i, delay in enumerate(self._delays()):
            settled, state, _ = self._run_once(delay)
            if not settled:
                stuck.append((i, round(delay * 1000, 1), state))
        self.assertEqual(stuck, [], f"{len(stuck)}/{self.REPEATS} tekrarda durum LISTEN'a dönmedi: {stuck}")



class TestCancelPlayAtomic(_TmpDirCase):
    """(b): worker iptal kontrolünü geçip play()'in İÇİNDEYKEN (ses henüz
    kuyruğa girmeden) gelen kesinti. Yarış Event'lerle zorlanır, zamanlama
    şansına bırakılmaz. Kilit varsa _do_interrupt play() bitene kadar
    bekler, stop() sesi keser; kilit yoksa stop() play()'den önce çalışır
    ve ses iptalden SONRA başlar."""

    def test_b_no_new_audio_after_cancel(self):
        h = self.make(llm_kwargs={"sentences": ("Birinci cümle.", "İkinci cümle.")}, tts_kwargs={"audio_s": 0.2})
        probe = _ProbingLock(h.c._playback_lock)
        h.c._playback_lock = probe
        in_play = threading.Event()
        release = threading.Event()
        hook_release_ok = []  # worker thread'indeki sonucu ana thread'de doğrulamak için

        def hook():
            h.speaker.before_play_hook = None  # yalnızca ilk play()
            in_play.set()
            hook_release_ok.append(release.wait(timeout=5.0))

        h.speaker.before_play_hook = hook
        _start_turn(h)
        self.assertTrue(in_play.wait(timeout=3.0), "worker play()'e ulaşmadı")

        interrupter_ident = []

        def interrupt():
            interrupter_ident.append(threading.get_ident())
            probe.watch_ident = threading.get_ident()
            h.c._handle_speech_start()  # vad_only: hemen keser

        t = threading.Thread(target=interrupt)
        t.start()
        # El sıkışma: araya giren thread kilidi almayı DENEDİ mi? Gelmezse test başarısız.
        self.assertTrue(probe.attempted.wait(timeout=3.0), "araya giren thread oynatma kilidini hiç denemedi")
        if probe.got_immediately:
            # Kilit play() sürerken boştaydı (atomiklik yok): kesintinin play()
            # bitmeden tamamlanmasını bekle ki sonuç zamanlamaya bağlı olmasın.
            t.join(timeout=3.0)
        release.set()
        t.join(timeout=3.0)
        self.assertFalse(t.is_alive())
        h.join_workers()

        self.assertEqual(hook_release_ok, [True], "worker play() içinde serbest bırakılmayı beklerken zaman aşımına uğradı")
        self.assertTrue(probe.would_block, "play() sürerken oynatma kilidi tutulmuyordu (iptal kontrolü + play() atomik değil)")

        stops = [e for e in h.speaker.events if e[0] == "stop" and e[2] == interrupter_ident[0]]
        self.assertEqual(len(stops), 1)
        plays = h.speaker.plays()
        self.assertEqual(len(plays), 1, "iptalden sonra ikinci cümle çalındı")
        self.assertLess(plays[0][1], stops[0][1], "ses iptalden SONRA başladı (iptal kontrolü + play() atomik değil)")
        self.assertTrue(h.wait_for(lambda: h.state() == LISTEN, timeout=1.0), f"durum {h.state()}'te kaldı")


class TestIgnoreAndWait(_TmpDirCase):
    def test_c_ignored_speech_does_not_open_turn_even_if_assistant_stops_first(self):
        strategy = IgnoreStrategy()
        h = self.make(
            strategy=strategy,
            asr=FakeASR(texts=("birinci", "hı hı")),
            llm_kwargs={"sentences": ("Tek cümle.",)},
            tts_kwargs={"audio_s": 0.3},
        )
        _start_turn(h)
        self.assertTrue(h.wait_for(lambda: h.state() == SPEAK), "asistan konuşmaya başlamadı")

        h.c._handle_speech_start()  # IGNORE
        self.assertEqual(strategy.calls, 1)

        # Konuşma sürerken yeni partial gelse de stratejiye tekrar sorulmamalı.
        h.asr.partials = [(100.0, "hı", 10.0, 0.0, 0.0)]
        h.vad._in_speech = True
        h.c._check_pending_partials()

        # Asistan cümlesini bitirip susar, kullanıcı konuşması ondan SONRA biter.
        self.assertTrue(h.wait_for(lambda: h.state() == LISTEN), "asistan susmadı")
        h.join_workers()
        h.vad._in_speech = False
        h.c._handle_speech_end()
        time.sleep(0.2)
        h.join_workers()

        self.assertEqual(len(h.llm.calls), 1, "IGNORE edilen konuşma yeni tur açtı")
        self.assertEqual(h.state(), LISTEN)
        self.assertEqual(strategy.calls, 1, "IGNORE sonrası stratejiye tekrar soruldu")
        self.assertEqual([m["content"] for m in h.c.history if m["role"] == "user"], ["birinci"])

    def test_d_wait_becomes_normal_turn_when_assistant_stops(self):
        h = self.make(
            strategy=WaitStrategy(),
            asr=FakeASR(texts=("birinci", "ikinci")),
            llm_kwargs={"sentences": ("Tek cümle.",)},
            tts_kwargs={"audio_s": 0.3},
        )
        _start_turn(h)
        self.assertTrue(h.wait_for(lambda: h.state() == SPEAK))
        h.c._handle_speech_start()  # WAIT
        self.assertEqual(h.state(), SPEAK, "WAIT asistanı kesmemeli")

        self.assertTrue(h.wait_for(lambda: h.state() == LISTEN), "asistan susmadı")
        h.join_workers()
        h.c._handle_speech_end()

        self.assertTrue(h.wait_for(lambda: len(h.llm.calls) == 2), "WAIT'teki konuşma yeni tur olmadı")
        self.assertEqual(h.llm.calls[1][-1], {"role": "user", "content": "ikinci"})
        self.assertTrue(h.wait_for(lambda: h.state() == LISTEN))


class TestNonBlockingFinal(_TmpDirCase):
    def test_e_main_loop_keeps_processing_chunks_during_final_asr(self):
        mic = ScriptedMic(n_chunks=70, pace_s=0.02)
        vad = ScriptedVAD({5: "SPEECH_START", 15: "SPEECH_END"})
        asr = FakeASR(texts=("merhaba",), final_delay_s=0.6)
        h = self.make(mic=mic, vad=vad, asr=asr)

        with contextlib.redirect_stdout(io.StringIO()):
            h.c.run()  # mic bitince KeyboardInterrupt -> _shutdown

        self.assertEqual(len(asr.final_calls), 1)
        _, f_start, f_end = asr.final_calls[0]
        inside = [t for t in vad.feed_times if f_start < t < f_end]
        gaps = [b - a for a, b in zip(vad.feed_times, vad.feed_times[1:])]
        self.assertGreaterEqual(len(inside), 15, f"final ASR sırasında yalnızca {len(inside)} chunk işlendi")
        self.assertLess(max(gaps), 0.2, f"ana döngü {max(gaps) * 1000:.0f} ms bloklandı")

        records = h.log_records()
        # Konuşma bitince durum ASR'ı beklemeden THINKING olur.
        speech_end = next(r for r in records if r["event"] == "speech_end")
        thinking = next(r for r in records if r["event"] == "state_change" and r["to"] == THINKING)
        asr_final = next(r for r in records if r["event"] == "asr_final")
        self.assertLess(thinking["elapsed_s"], asr_final["elapsed_s"])
        self.assertLess(thinking["elapsed_s"] - speech_end["elapsed_s"], 0.1)

        # Yeni log alanları
        vad_events = [r for r in records if r["event"] == "vad_event"]
        start = next(r for r in vad_events if r["kind"] == "SPEECH_START")
        end = next(r for r in vad_events if r["kind"] == "SPEECH_END")
        self.assertEqual(start["audio_ms"], 100.0)
        self.assertEqual(start["onset_ms"], -180.0)
        self.assertEqual(end["audio_ms"], 300.0)
        self.assertEqual((start["utt"], end["utt"], asr_final["utt"]), (1, 1, 1))
        latency = next(r for r in records if r["event"] == "response_latency")
        self.assertGreaterEqual(latency["ms"], 600.0, "response_latency final ASR süresini içermeli")

    def test_empty_final_text_returns_to_listen(self):
        h = self.make(asr=FakeASR(texts=("",), final_delay_s=0.1))
        _start_turn(h)
        self.assertEqual(h.state(), THINKING, "konuşma bitince durum hemen THINKING olmalı")
        self.assertTrue(h.wait_for(lambda: h.state() == LISTEN), "boş metinde LISTEN'a dönülmedi")
        h.join_workers()
        self.assertEqual(h.llm.calls, [], "boş metinde LLM çağrıldı")
        self.assertEqual(h.c.history, [], "boş metin geçmişe eklendi")

    def test_final_asr_error_logs_and_returns_to_listen(self):
        asr = FakeASR(texts=(RuntimeError("model bozuk"), "ikinci"), final_delay_s=0.05)
        h = self.make(asr=asr, llm_kwargs={"sentences": ("Tamam.",)})
        _start_turn(h)
        self.assertTrue(h.wait_for(lambda: h.state() == LISTEN), f"ASR hatasında durum {h.state()}'te kaldı")
        h.join_workers()

        records = h.log_records()
        errors = [r for r in records if r["event"] == "asr_error"]
        self.assertEqual(len(errors), 1)
        self.assertIn("model bozuk", errors[0]["error"])
        self.assertEqual(errors[0]["utt"], 0)  # run() dışında sürülünce utt sayacı artmaz
        self.assertEqual(h.llm.calls, [])
        self.assertEqual(h.c.history, [])

        # Sonraki konuşma normal çalışmaya devam eder.
        _start_turn(h)
        self.assertTrue(h.wait_for(lambda: len(h.llm.calls) == 1 and h.state() == LISTEN, timeout=3.0))
        self.assertEqual(h.llm.calls[0][-1], {"role": "user", "content": "ikinci"})

    def test_tts_error_logs_worker_error_and_returns_to_listen(self):
        h = self.make(asr=FakeASR(texts=("bir", "iki")), llm_kwargs={"sentences": ("Tamam.",)})
        h.tts.fail_with = OSError("piper çöktü")
        _start_turn(h)
        self.assertTrue(h.wait_for(lambda: h.state() == LISTEN), f"TTS hatasında durum {h.state()}'te kaldı")
        h.join_workers()

        records = h.log_records()
        errors = [r for r in records if r["event"] == "worker_error"]
        self.assertEqual(len(errors), 1)
        self.assertIn("OSError: piper çöktü", errors[0]["error"])
        turn_end = next(r for r in records if r["event"] == "turn_end")
        self.assertEqual((turn_end["reason"], turn_end["interrupted"]), ("error", False))

        # Sonraki tur normal çalışır.
        h.tts.fail_with = None
        _start_turn(h)
        self.assertTrue(h.wait_for(lambda: len(h.speaker.plays()) == 1 and h.state() == LISTEN, timeout=3.0))

    def test_two_utterances_during_final_asr_keep_order_and_single_worker(self):
        asr = FakeASR(texts=("bir", "iki", "üç"), final_delay_s=0.3)
        h = self.make(asr=asr, llm_kwargs={"sentences": ("Tamam.",)})
        main_ident = threading.get_ident()

        _start_turn(h)  # bir: final ASR sürüyor (THINKING)
        time.sleep(0.05)
        h.c._handle_speech_start()  # vad_only: THINKING'de kesinti
        h.c._handle_speech_end()  # iki
        time.sleep(0.05)
        h.c._handle_speech_start()
        h.c._handle_speech_end()  # üç

        self.assertTrue(
            h.wait_for(lambda: len(h.llm.calls) == 1 and h.state() == LISTEN, timeout=5.0),
            f"son tur tamamlanmadı (state={h.state()}, llm={len(h.llm.calls)})",
        )
        h.join_workers()

        users = [m["content"] for m in h.c.history if m["role"] == "user"]
        self.assertEqual(users, ["bir", "iki", "üç"])
        self.assertEqual([m["content"] for m in h.llm.calls[0] if m["role"] == "user"], ["bir", "iki", "üç"])
        self.assertEqual(asr.max_concurrent_finals, 1, "iki final ASR aynı anda çalıştı")
        self.assertEqual([u for u, _, _ in asr.final_calls], sorted(u for u, _, _ in asr.final_calls))
        self.assertEqual(h.monitor.violations, 0, "iki worker aynı anda LLM/TTS/SpeakerOut kullandı")
        self.assertEqual(h.monitor.max_concurrent, 1)
        self.assertTrue(all(e[2] != main_ident for e in h.speaker.plays()), "ana thread ses çaldı")

    def test_new_worker_waits_while_cancelled_worker_is_still_in_tts(self):
        """Gerçek çakışma: worker A SPEAK'te kesilir ama hâlâ ikinci cümlenin
        TTS sentezinin içindedir; worker B (final ASR anında biter) hemen
        başlar. B, A bitene kadar LLM/TTS/SpeakerOut'a dokunmamalı."""
        asr = FakeASR(texts=("bir", "iki"), final_delay_s=0.0)
        h = self.make(
            asr=asr,
            llm_kwargs={"sentences": ("Birinci.", "İkinci.")},
            tts_kwargs={"delay_s": 0.2, "audio_s": 0.05},
        )
        _start_turn(h)
        worker_a = h.c._worker_thread
        self.assertTrue(h.wait_for(lambda: h.tts.calls >= 2, timeout=3.0), "A ikinci cümlenin TTS'ine girmedi")
        self.assertEqual(h.monitor.active, {worker_a.ident}, "A şu an TTS içinde olmalı")

        h.c._handle_speech_start()  # A'yı keser (A hâlâ TTS'te)
        h.c._handle_speech_end()  # B başlar
        worker_b = h.c._worker_thread
        self.assertIsNot(worker_a, worker_b)
        self.assertTrue(worker_a.is_alive(), "çakışma kurulamadı: A çoktan bitmiş")

        self.assertTrue(
            h.wait_for(lambda: len(h.llm.calls) == 2 and h.state() == LISTEN, timeout=5.0),
            f"B tamamlanmadı (state={h.state()}, llm={len(h.llm.calls)})",
        )
        h.join_workers()
        self.assertEqual(h.monitor.violations, 0, "iki worker aynı anda LLM/TTS/SpeakerOut kullandı")
        self.assertEqual(h.monitor.max_concurrent, 1)
        a_plays = [e for e in h.speaker.plays() if e[2] == worker_a.ident]
        self.assertEqual(len(a_plays), 1, "A iptalden sonra ses çaldı")

    def test_turn_cancelled_in_thinking_logs_interrupted_true(self):
        asr = FakeASR(texts=("bir", ""), final_delay_s=0.3)
        h = self.make(asr=asr)
        _start_turn(h)
        time.sleep(0.05)
        h.c._handle_speech_start()  # THINKING'de kesinti (ilk ses çalmadan)
        h.c._handle_speech_end()
        self.assertTrue(h.wait_for(lambda: h.state() == LISTEN, timeout=3.0))
        h.join_workers()

        records = h.log_records()
        turn_ends = [r for r in records if r["event"] == "turn_end"]
        self.assertEqual(len(turn_ends), 1)
        self.assertIs(turn_ends[0]["interrupted"], True)
        self.assertEqual(turn_ends[0]["reason"], "user")
        self.assertEqual(turn_ends[0]["played"], 0)
        interrupts = [r for r in records if r["event"] == "interrupt"]
        self.assertEqual([r["state"] for r in interrupts], [THINKING])
        decision = next(r for r in records if r["event"] == "barge_in_decision")
        self.assertEqual(decision["state"], THINKING)
        self.assertEqual(h.c._interrupt_counts_by_state, {SPEAK: 0, THINKING: 1})
        self.assertEqual(h.c._interrupt_latencies_ms, [], "THINKING kesintisi barge-in gecikmesine karışmamalı")
        self.assertEqual(h.llm.calls, [])

    def test_shutdown_waits_for_all_workers_before_closing_resources(self):
        # final_delay_s, ikinci worker'ın önceki worker'ı kapanışa bakmadan
        # beklediği 2 sn'den (controller._wait_previous_worker) UZUN ve
        # SHUTDOWN_TIMEOUT_S'den (5 sn) KISA olmalı: yoksa "yalnızca en yeni
        # worker'ı bekle" hatası da dolaylı olarak birinciyi bekler ve test
        # hatayı yakalayamaz.
        asr = _SignalingASR(texts=("bir", "iki"), final_delay_s=2.6)
        h = self.make(asr=asr)
        _start_turn(h)
        self.assertTrue(asr.final_started.wait(timeout=3.0), "birinci worker final ASR'a girmedi")
        h.c._handle_speech_start()
        h.c._handle_speech_end()  # ikinci worker, birinciyi bekliyor
        workers = [t for t, _ in h.c._workers]
        self.assertEqual(len(workers), 2)

        alive_at_close = []
        asr.on_close = lambda: alive_at_close.extend(t.is_alive() for t in workers)

        start = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            h.c._shutdown()
        elapsed = time.perf_counter() - start

        self.assertLess(elapsed, h.c.SHUTDOWN_TIMEOUT_S, f"kapanış {elapsed:.1f} sn sürdü")
        self.assertEqual(alive_at_close, [False, False], "ASR kapatılırken hâlâ çalışan worker vardı")
        self.assertTrue(all(not t.is_alive() for t in workers))

    def test_shutdown_during_speak_is_not_an_interrupt(self):
        h = self.make(llm_kwargs={"sentences": ("Uzun bir cümle.",)}, tts_kwargs={"audio_s": 0.5})
        _start_turn(h)
        self.assertTrue(h.wait_for(lambda: h.state() == SPEAK))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            h.c._shutdown()

        records = h.log_records()
        turn_ends = [r for r in records if r["event"] == "turn_end"]
        self.assertEqual(len(turn_ends), 1)
        self.assertIs(turn_ends[0]["interrupted"], False)
        self.assertEqual(turn_ends[0]["reason"], "shutdown")
        self.assertEqual([r for r in records if r["event"] == "interrupt"], [])
        session_end = next(r for r in records if r["event"] == "session_end")
        self.assertEqual((session_end["interrupts"], session_end["interrupts_speak"]), (0, 0))

    def test_shutdown_gives_up_after_total_timeout(self):
        asr = FakeASR(texts=("bir",), final_delay_s=3.0)  # sınırdan uzun süren worker
        h = self.make(asr=asr)
        h.c.SHUTDOWN_TIMEOUT_S = 0.3
        _start_turn(h)
        time.sleep(0.05)

        stderr = io.StringIO()
        start = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            h.c._shutdown()
        elapsed = time.perf_counter() - start

        self.assertLess(elapsed, 1.5, f"kapanış takıldı ({elapsed:.1f} sn)")
        self.assertIn("bitmedi", stderr.getvalue())
        self.assertTrue(asr.closed)


class TestInterruptAfterWorkerFinished(_TmpDirCase):
    """Strateji SPEAK'te INTERRUPT dedi ama worker o arada doğal olarak
    bitip LISTEN'a döndü: kesinti ve gecikme sayılmamalı, konuşma normal
    kullanıcı turu olmalı. Yarış, durum doğrudan LISTEN'a çekilerek
    deterministik kurulur."""

    def test_interrupt_not_counted_when_worker_already_finished(self):
        h = self.make(asr=FakeASR(texts=("birinci", "ikinci")), llm_kwargs={"sentences": ("Tamam.",)})
        _start_turn(h)
        self.assertTrue(h.wait_for(lambda: len(h.llm.calls) == 1 and h.state() == LISTEN, timeout=3.0))
        h.join_workers()
        plays_before = len(h.speaker.plays())

        # Karar anında durum SPEAK görülmüştü; _do_interrupt çalıştığında worker bitmiş.
        h.c._handle_speech_start()  # LISTEN: normal konuşma başlangıcı (asr.reset)
        h.c._utt_mode = "pending"
        h.c._apply_decision("INTERRUPT", SPEAK)

        self.assertEqual(h.c._interrupt_count, 0)
        self.assertEqual(h.c._interrupt_counts_by_state, {SPEAK: 0, THINKING: 0})
        self.assertEqual(h.c._interrupt_latencies_ms, [])
        records = h.log_records()
        self.assertEqual([r for r in records if r["event"] == "interrupt"], [])
        skipped = [r for r in records if r["event"] == "interrupt_skipped"]
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]["decision_state"], SPEAK)

        # Konuşma bitince normal kullanıcı turu olur.
        h.c._handle_speech_end()
        self.assertTrue(h.wait_for(lambda: len(h.llm.calls) == 2 and h.state() == LISTEN, timeout=3.0))
        self.assertEqual(h.llm.calls[1][-1], {"role": "user", "content": "ikinci"})
        self.assertEqual(len(h.speaker.plays()), plays_before + 1)


class TestVadOnlyBehaviour(_TmpDirCase):
    def test_vad_only_interrupts_immediately_in_speak(self):
        h = self.make(llm_kwargs={"sentences": ("Uzun bir cümle.",)}, tts_kwargs={"audio_s": 0.5})
        _start_turn(h)
        self.assertTrue(h.wait_for(lambda: h.state() == SPEAK))

        h.c._handle_speech_start()
        self.assertEqual(h.state(), LISTEN, "vad_only SPEAK'te konuşma başlayınca hemen kesmeli")
        h.join_workers()

        records = h.log_records()
        turn_end = next(r for r in records if r["event"] == "turn_end")
        self.assertEqual((turn_end["interrupted"], turn_end["reason"]), (True, "user"))
        decision = next(r for r in records if r["event"] == "barge_in_decision")
        self.assertEqual((decision["decision"], decision["state"]), ("INTERRUPT", SPEAK))
        interrupt = next(r for r in records if r["event"] == "interrupt")
        self.assertEqual(interrupt["state"], SPEAK)
        self.assertIn("cutoff_ms", interrupt)
        self.assertEqual(len(h.c._interrupt_latencies_ms), 1)
        self.assertEqual(len(h.speaker.plays()), 1)


class TestSessionStartLatency(unittest.TestCase):
    def test_session_start_logs_stream_latencies(self):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            h = Harness(Path(tmp), mic=ScriptedMic(1))
            h.mic.latency_s = 0.012
            h.speaker.latency_s = 0.034
            with contextlib.redirect_stdout(io.StringIO()):
                h.c.run()
            start = [r for r in h.log_records() if r["event"] == "session_start"][0]
            h.close()
        self.assertEqual((start["input_latency_s"], start["output_latency_s"]), (0.012, 0.034))

    def test_session_start_logs_session_info_and_wav_offset(self):
        import contextlib
        import io
        import wave

        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            h = Harness(Path(tmp), mic=ScriptedMic(3))
            time.sleep(0.3)  # model yükleme/ısınma gibi: ilk chunk'tan önce boşluk
            with contextlib.redirect_stdout(io.StringIO()):
                h.c.run()
            records = h.log_records()
            start = [r for r in records if r["event"] == "session_start"][0]
            with wave.open(str(Path(tmp) / f"{h.c.session_id}.wav"), "rb") as w:
                left = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, 2)[:, 0]
            h.close()
        self.assertEqual(records[0]["event"], "session_start")
        for key in (
            "decision_windows_ms",
            "barge_in_decision_window_ms",
            "barge_in_decision_lead_ms",
            "decision_asr_at_ms",
            "decision_asr_preroll_ms",
            "barge_in_min_duration_ms",
            "vad",
            "asr",
            "git_commit",
            "chunk_samples",
            "sample_rate",
            "mic_wav_offset_samples",
            "wav_epoch_offset_s",
        ):
            self.assertIn(key, start)
        self.assertEqual(start["chunk_samples"], 320)
        self.assertEqual(set(start["vad"]), {"threshold", "min_speech_ms", "min_silence_ms"})
        self.assertIn("final_model", start["asr"])
        self.assertIn("partial_model", start["asr"])
        # Ofset: WAV sol kanalının başındaki sessizlik dolgusu kadar (~300 ms).
        offset = start["mic_wav_offset_samples"]
        self.assertGreater(offset, 0.2 * 16000)
        self.assertTrue((left[:offset] == 0).all())

    def test_git_commit_reader(self):
        from modules.controller import read_git_commit

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            self.assertIsNone(read_git_commit(repo))  # .git yok
            (repo / ".git" / "refs" / "heads").mkdir(parents=True)
            (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
            (repo / ".git" / "refs" / "heads" / "main").write_text("a" * 40 + "\n")
            self.assertEqual(read_git_commit(repo), "a" * 40)
            (repo / ".git" / "refs" / "heads" / "main").unlink()
            (repo / ".git" / "packed-refs").write_text("# pack\n" + "b" * 40 + " refs/heads/main\n")
            self.assertEqual(read_git_commit(repo), "b" * 40)
            (repo / ".git" / "HEAD").write_text("c" * 40 + "\n")  # detached
            self.assertEqual(read_git_commit(repo), "c" * 40)


if __name__ == "__main__":
    unittest.main()
