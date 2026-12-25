"""tools/replay_session.py: sentetik WAV + JSONL üzerinde, modelsiz
(VAD olasılığı enerjiden, ASR sahte)."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import replay_session as rs  # noqa: E402
from modules.asr import TranscriptionResult  # noqa: E402
from modules.vad import VAD  # noqa: E402

SR = 16000
OFFSET = 1600  # WAV başındaki sessizlik dolgusu (100 ms)
EPOCH = 0.25  # WAV 0. örneğinin log saati
MIC0 = EPOCH + OFFSET / SR  # mikrofonun 0. örneğinin log saati


class EnergyVAD(VAD):
    """Gerçek VAD durum makinesi; olasılık pencere enerjisinden (model yok)."""

    def __init__(self, cfg):
        self.threshold = cfg.vad_threshold
        self.min_speech_ms = cfg.vad_min_speech_ms
        self.min_silence_ms = cfg.vad_min_silence_ms
        self._model = SimpleNamespace(reset_states=lambda: None)
        self.reset()

    def _run_model(self, window):
        return 0.95 if float(np.abs(window).mean()) > 0.05 else 0.02


def _mic(total_ms: int, bursts: list) -> np.ndarray:
    mic = np.full(int(total_ms * SR / 1000), 0.002, dtype=np.float32)  # tam sıfır değil
    for start_ms, end_ms in bursts:
        mic[int(start_ms * SR / 1000) : int(end_ms * SR / 1000)] = 0.3
    return mic


def _live_vad_events(mic: np.ndarray, chunk: int = 320) -> list:
    """Canlı logdaki vad_event'ler (aynı VAD ile)."""
    cfg = rs.session_config({}, {})
    out, utt = [], 0
    for trace in rs.run_vad(mic, cfg, EnergyVAD):
        for kind, ts, onset in trace.events:
            if kind == "SPEECH_START":
                utt += 1
            rec = {"event": "vad_event", "kind": kind, "audio_ms": ts, "utt": utt, "elapsed_s": MIC0 + ts / 1000 + 0.01}
            if kind == "SPEECH_START":
                rec["onset_ms"] = onset
            out.append(rec)
    return out


def _write_session(tmp: Path, name: str, mic: np.ndarray, events: list) -> Path:
    stem = tmp / name
    left = np.concatenate([np.zeros(OFFSET, dtype=np.float32), mic])
    pcm = (np.stack([left, np.zeros_like(left)], axis=1) * 32767.0).astype(np.int16)
    with wave.open(str(stem.with_suffix(".wav")), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    events = sorted(events, key=lambda e: e["elapsed_s"])
    stem.with_suffix(".jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    return stem


def _start(strategy="duration", **extra) -> dict:
    rec = {
        "event": "session_start",
        "elapsed_s": MIC0 + 0.02,
        "strategy": strategy,
        "sample_rate": SR,
        "chunk_samples": 320,
        "decision_windows_ms": [300, 500, 750],
        "barge_in_decision_window_ms": 750,
        "barge_in_decision_lead_ms": 30,
        "decision_asr_at_ms": [300, 520],
        "decision_asr_preroll_ms": 0,
        "barge_in_min_duration_ms": 600,
        "vad": {"threshold": 0.5, "min_speech_ms": 250, "min_silence_ms": 500},
        "mic_wav_offset_samples": OFFSET,
        "wav_epoch_offset_s": EPOCH,
    }
    rec.update(extra)
    return rec


def _assistant(turn_start: float, turn_end: float, sentence_start: float, duration_ms: float, interrupt_at=None):
    """Yeni biçim zaman çizelgesi: bir tur, bir cümle (log saatinde)."""
    end = interrupt_at if interrupt_at is not None else turn_end
    played_ms = (end - sentence_start) * 1000 if interrupt_at is not None else duration_ms
    ev = [
        {
            "event": "tts_start",
            "elapsed_s": sentence_start + 0.001,
            "text": "Randevunuz yarın saat onda, lütfen kimliğinizi getirin.",
            "utt": 0,
            "sound_start_s": sentence_start,
            "duration_ms": duration_ms,
        },
        {
            "event": "tts_end",
            "elapsed_s": sentence_start + played_ms / 1000 + 0.001,
            "text": "x",
            "played_ms": played_ms,
            "completed": interrupt_at is None,
        },
        {"event": "turn_timeline", "elapsed_s": end + 0.002, "utt": 0, "start_s": turn_start, "end_s": end},
    ]
    if interrupt_at is not None:
        ev.append({"event": "interrupt", "elapsed_s": interrupt_at + 0.01, "interrupt_at_s": interrupt_at, "cutoff_ms": 5})
    return ev


def _decision(utt, decision, source, voiced=None):
    return {"event": "decision", "elapsed_s": 100.0, "utt": utt, "decision": decision, "source": source, "voiced_ms": voiced}


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_main(self, argv, model_asr=None):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            rows = rs.main(argv + ["--out", str(self.tmp / "out")], vad_factory=EnergyVAD, model_asr=model_asr)
        return rows, out.getvalue()

    def session(self, name="s1", strategy="duration", interrupt_long=True, start_extra=None):
        """Asistan 0.5-10 sn konuşur; kullanıcı 2000-2400 ms (kısa) ve
        5000-6200 ms (uzun) konuşur. Canlıda kısa IGNORE, uzun INTERRUPT
        (onset+720'de keser)."""
        mic = _mic(9000, [(2000, 2400), (5000, 6200)])
        vad_events = _live_vad_events(mic)
        onsets = {e["utt"]: e["onset_ms"] for e in vad_events if e["kind"] == "SPEECH_START"}
        interrupt_at = MIC0 + (onsets[2] + 720) / 1000 + 0.005 if interrupt_long else None
        events = [_start(strategy, **(start_extra or {}))] + vad_events
        events += _assistant(MIC0 + 0.4, MIC0 + 8.5, MIC0 + 0.5, 7500, interrupt_at)
        events += [_decision(1, "IGNORE", "window", 400.0), _decision(2, "INTERRUPT", "window", 704.0)]
        return _write_session(self.tmp, name, mic, events), onsets


class TestReplayMatchesLive(_Case):
    def test_duration_reproduces_live_decisions_and_onsets(self):
        stem, onsets = self.session()
        rows, out = self.run_main([str(stem)])
        speak = [r for r in rows if r["phase"] == "speak"]
        self.assertEqual([(r["decision"], r["source"]) for r in speak], [("IGNORE", "window"), ("INTERRUPT", "window")])
        self.assertEqual([r["onset_diff_ms"] for r in speak], [0.0, 0.0])
        self.assertEqual([rs.live_match(r) for r in speak], ["same", "same"])
        self.assertEqual(speak[1]["decision_latency_ms"], 720.0)  # lead 30
        self.assertFalse(any(r["truncated"] for r in speak))
        self.assertIn("canlıyla aynı: 2/2", out)
        self.assertEqual([r["live_strategy"] for r in speak], ["duration", "duration"])
        self.assertEqual([r["live_decision_latency_ms"] for r in speak], [None, None])  # sentetik log: alan yok
        self.assertEqual(rs.live_utterances([
            {"event": "vad_event", "kind": "SPEECH_START", "utt": 1, "onset_ms": 0.0, "audio_ms": 288.0},
            _decision(1, "IGNORE", "window") | {"decision_latency_ms": 761.2},
        ])[1]["latency_ms"], 761.2)
        self.assertNotIn("UYARI", out)

    def test_same_command_twice_gives_identical_output(self):
        stem, _ = self.session()
        _, out1 = self.run_main([str(stem), "--strategy", "duration", "vad_only"])
        files1 = {p.name: p.read_bytes() for p in (self.tmp / "out").iterdir()}
        _, out2 = self.run_main([str(stem), "--strategy", "duration", "vad_only"])
        files2 = {p.name: p.read_bytes() for p in (self.tmp / "out").iterdir()}
        self.assertEqual(out1, out2)
        self.assertEqual(files1, files2)
        self.assertEqual(len(files1), 2)


class TestTruncated(_Case):
    def test_original_silenced_before_cut_is_truncated(self):
        """Özgün oturum vad_only: uzun konuşmada SPEECH_START'ta (~onset+290)
        susturuldu. duration ile 750 penceresi (kesim onset+720) truncated."""
        mic = _mic(9000, [(5000, 6200)])
        vad_events = _live_vad_events(mic)
        start = next(e for e in vad_events if e["kind"] == "SPEECH_START")
        interrupt_at = MIC0 + start["audio_ms"] / 1000 + 0.02
        events = [_start("vad_only")] + vad_events + _assistant(MIC0 + 0.4, MIC0 + 8.5, MIC0 + 0.5, 7500, interrupt_at)
        events.append(_decision(1, "INTERRUPT", "speech_start"))
        stem = _write_session(self.tmp, "t1", mic, events)
        rows, _ = self.run_main([str(stem), "--strategy", "vad_only", "duration"])
        by_strategy = {r["strategy"]: r for r in rows if r["phase"] == "speak"}
        self.assertFalse(by_strategy["vad_only"]["truncated"])
        self.assertEqual(rs.live_match(by_strategy["vad_only"]), "same")
        self.assertTrue(by_strategy["duration"]["truncated"])
        self.assertEqual(by_strategy["duration"]["decision"], "INTERRUPT")
        self.assertEqual(by_strategy["duration"]["context_spoken"], "")  # tur bitmiş: bağlam yok


class TestAlignment(_Case):
    def test_old_log_without_offset_uses_leading_zeros(self):
        stem, _ = self.session(start_extra={"mic_wav_offset_samples": None, "wav_epoch_offset_s": None})
        session = rs.load_session(stem)
        self.assertEqual((session.alignment.offset_samples, session.alignment.offset_source), (OFFSET, "zeros"))
        self.assertEqual(session.alignment.epoch_source, "assumed_0")
        rows, out = self.run_main([str(stem)])
        self.assertEqual([r["onset_diff_ms"] for r in rows if r["phase"] == "speak"], [0.0, 0.0])

    def test_wrong_offset_warns(self):
        stem, _ = self.session(start_extra={"mic_wav_offset_samples": OFFSET - 1600})  # 100 ms kayık
        rows, out = self.run_main([str(stem)])
        self.assertIn("UYARI", out)
        self.assertIn("32 ms içinde", out)
        self.assertTrue(all(r["live_utt"] is None for r in rows))  # 100 ms fark: eşleşme yok


class TestSessionWarnings(_Case):
    def test_overflow_and_clock_gap_flagged(self):
        stem, _ = self.session()
        rows, out = self.run_main([str(stem)])
        self.assertEqual({r["session_warnings"] for r in rows}, {""})
        self.assertNotIn("UYARI", out)
        events = rs.load_events(stem.with_suffix(".jsonl"))
        events.append({"event": "mic_overflow", "elapsed_s": 3.0, "new": 2, "total": 2})
        for e in events:
            if e["event"] == "vad_event" and e["kind"] == "SPEECH_END":
                e["elapsed_s"] += 0.2  # ses/log saat farkı ~210 ms
                break
        stem.with_suffix(".jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
        rows, out = self.run_main([str(stem)])
        warnings = {r["session_warnings"] for r in rows}
        self.assertEqual(len(warnings), 1)
        (w,) = warnings
        self.assertIn("mic_overflow=2", w)
        self.assertIn("clock_gap_ms=210", w)
        self.assertIn("UYARI: oturum", out)

    def test_clock_gap_threshold(self):
        self.assertEqual(rs.session_warnings([], [99.9, -50.0]), [])
        self.assertEqual(rs.session_warnings([], [100.1]), ["clock_gap_ms=100"])
        self.assertEqual(rs.session_warnings([], [-120.0]), ["clock_gap_ms=120"])


class TestOneToOneMatching(unittest.TestCase):
    def test_each_live_utt_matched_once_within_32_ms(self):
        live = [{"utt": 1, "onset_ms": 1000.0}, {"utt": 2, "onset_ms": 1060.0}]
        used = set()
        self.assertEqual(rs.match_live(live, 1010.0, used)["utt"], 1)
        self.assertIsNone(rs.match_live(live, 1005.0, used))  # 1 kullanıldı, 2 55 ms uzakta
        self.assertEqual(rs.match_live(live, 1092.0, used)["utt"], 2)  # tam 32 ms: eşleşir
        self.assertIsNone(rs.match_live([live[1]], 1093.0, set()))  # 33 ms: eşleşmez
        self.assertEqual(used, {1, 2})


class TestOverrides(_Case):
    def test_cli_overrides_min_duration_lead_and_window(self):
        stem, onsets = self.session()
        rows, _ = self.run_main([str(stem), "--min-duration", "300", "--lead", "0", "--window", "500"])
        speak = [r for r in rows if r["phase"] == "speak"]
        self.assertEqual([r["decision"] for r in speak], ["INTERRUPT", "INTERRUPT"])
        self.assertEqual([r["decision_latency_ms"] for r in speak], [500.0, 500.0])
        self.assertEqual({r["applied_window_ms"] for r in rows}, {500.0})
        self.assertEqual({r["lead_ms"] for r in rows}, {0.0})

    def test_session_settings_used_when_no_cli(self):
        stem, _ = self.session(start_extra={"barge_in_min_duration_ms": 300, "barge_in_decision_lead_ms": 0})
        cfg = rs.session_config(rs.load_session(stem).start, {})
        self.assertEqual((cfg.min_duration_ms, cfg.lead_ms), (300.0, 0.0))
        self.assertEqual(cfg.sources["min_duration_ms"], "log")


class TestAsrSources(_Case):
    def test_model_asr_virtual_latency(self):
        """--asr model: hazır olma anı başlangıç + sanal gecikme. 150 ms'de
        520 tiny'si 720 kesimine yetişir; 300 ms'de yetişmez, 300 tiny'si kullanılır."""
        stem, _ = self.session(interrupt_long=False)
        calls = []

        def transcribe(audio):
            calls.append(len(audio))
            return TranscriptionResult(text=f"{len(audio) * 1000 // SR}ms", no_speech_prob=0.0, avg_logprob=0.0)

        for latency, expected in ((150, "520ms"), (300, "300ms")):
            asr = rs.ModelAsr(latency, SR, transcribe=transcribe)
            rows, _ = self.run_main([str(stem), "--asr", "model", "--asr-latency-ms", str(latency)], model_asr=asr)
            long = [r for r in rows if r["phase"] == "speak"][1]
            self.assertEqual(long["asr_text"], expected, latency)

    def test_log_asr_uses_recorded_result_and_times(self):
        stem, onsets = self.session(interrupt_long=False)
        events = rs.load_events(stem.with_suffix(".jsonl"))
        t = MIC0 + (onsets[2] + 520) / 1000
        events.append(
            {"event": "decision_asr", "elapsed_s": t + 0.5, "utt": 2, "at_ms": 520, "text": "dur bir saniye",
             "start_s": t, "end_s": t + 0.1, "no_speech_prob": 0.1, "avg_logprob": -0.2}
        )
        events.append(
            {"event": "decision_asr", "elapsed_s": t + 0.5, "utt": 1, "at_ms": 300, "text": "geç", "start_s": t,
             "end_s": MIC0 + 60, "no_speech_prob": 0.1, "avg_logprob": -0.2}
        )
        stem.with_suffix(".jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
        rows, _ = self.run_main([str(stem), "--asr", "log"])
        short, long = [r for r in rows if r["phase"] == "speak"]
        self.assertEqual(long["asr_text"], "dur bir saniye")
        self.assertEqual(short["asr_reason"], "late")  # kayıtta kesimden sonra bitmiş
        rows, _ = self.run_main([str(stem), "--asr", "none"])
        self.assertEqual([r["asr_reason"] for r in rows if r["phase"] == "speak"], ["not_scheduled", "not_scheduled"])


class TestEstimatedTimeline(_Case):
    def test_old_log_interrupt_after_turn_end_marks_turn_interrupted(self):
        """Eski log: worker'ın turn_end(reason=user) kaydı main thread'in
        interrupt kaydından ÖNCE; tur yine de kesilmiş sayılır, bitişi kesinti anı."""
        align = rs.Alignment(0, "log", 0.0, "log")
        events = [
            {"event": "vad_event", "kind": "SPEECH_END", "audio_ms": 1000.0, "utt": 1, "elapsed_s": 1.01},
            {"event": "asr_final", "utt": 1, "text": "merhaba", "elapsed_s": 1.5},
            {"event": "tts_start", "text": "Bir iki üç dört.", "elapsed_s": 2.0},
            {"event": "turn_end", "reason": "user", "elapsed_s": 2.51},
            {"event": "tts_end", "text": "Bir iki üç dört.", "elapsed_s": 2.52},
            {"event": "interrupt", "cutoff_ms": 20.0, "elapsed_s": 2.52},
            {"event": "vad_event", "kind": "SPEECH_END", "audio_ms": 4000.0, "utt": 2, "elapsed_s": 4.01},
            {"event": "asr_final", "utt": 2, "text": "tamam", "elapsed_s": 4.5},
            {"event": "tts_start", "text": "Kısa.", "elapsed_s": 5.0},
            {"event": "tts_end", "text": "Kısa.", "elapsed_s": 5.4},
            {"event": "turn_end", "reason": "completed", "elapsed_s": 5.4},
        ]
        tl = rs.build_timeline(events, align)
        self.assertFalse(tl.exact)
        self.assertEqual(tl.interrupted, {1})
        self.assertAlmostEqual(tl.turns[0]["end_s"], 2.5)
        self.assertAlmostEqual(tl.turns[1]["end_s"], 5.4)
        cut, done = tl.segments
        self.assertFalse(cut["completed"])
        self.assertAlmostEqual(cut["duration_ms"], len(cut["text"]) * 400 / len("Kısa."))  # oturumun hızından
        self.assertTrue(done["completed"])


class TestLegacyLogs(unittest.TestCase):
    """reason/decision alanlarından önceki loglar (ör. 20261222_120400)."""

    def test_turn_end_without_reason_uses_interrupted_flag_and_interrupt_event(self):
        align = rs.Alignment(0, "log", 0.0, "log")
        events = [
            {"event": "vad_event", "kind": "SPEECH_END", "audio_ms": 1000.0, "utt": 1, "elapsed_s": 1.01},
            {"event": "asr_final", "utt": 1, "text": "merhaba", "elapsed_s": 1.5},
            {"event": "tts_start", "text": "Bir iki üç dört.", "elapsed_s": 2.0},
            {"event": "turn_end", "interrupted": True, "played": 1, "elapsed_s": 2.51},
            {"event": "tts_end", "text": "Bir iki üç dört.", "elapsed_s": 2.52},
            {"event": "interrupt", "cutoff_ms": 20.0, "elapsed_s": 2.52},
            {"event": "vad_event", "kind": "SPEECH_END", "audio_ms": 4000.0, "utt": 2, "elapsed_s": 4.01},
            {"event": "asr_final", "utt": 2, "text": "tamam", "elapsed_s": 4.5},
            {"event": "tts_start", "text": "Kısa.", "elapsed_s": 5.0},
            {"event": "tts_end", "text": "Kısa.", "elapsed_s": 5.4},
            {"event": "turn_end", "interrupted": True, "played": 1, "elapsed_s": 5.4},  # kapanış: interrupt yok
        ]
        tl = rs.build_timeline(events, align)
        self.assertEqual(tl.interrupted, {1})
        self.assertAlmostEqual(tl.turns[0]["end_s"], 2.5)
        self.assertTrue(any("kapanış" in n for n in tl.notes))

    def test_live_decision_from_barge_in_decision_without_utt(self):
        events = [
            {"event": "vad_event", "kind": "SPEECH_START", "audio_ms": 500.0, "onset_ms": 212.0, "utt": 1, "elapsed_s": 1},
            {"event": "vad_event", "kind": "SPEECH_START", "audio_ms": 3000.0, "onset_ms": 2712.0, "utt": 2, "elapsed_s": 3},
            {"event": "barge_in_decision", "hook": "on_user_speech_start", "decision": "INTERRUPT", "elapsed_s": 3},
            {"event": "vad_event", "kind": "SPEECH_START", "audio_ms": 6000.0, "onset_ms": 5712.0, "utt": 3, "elapsed_s": 6},
            {"event": "barge_in_decision", "hook": "on_partial", "decision": "WAIT", "elapsed_s": 6},
        ]
        live = rs.live_utterances(events)
        self.assertEqual([(u["decision"], u["source"]) for u in live.values()],
                         [(None, None), ("INTERRUPT", "speech_start"), (None, None)])
        # decision olayı olan yeni loglarda barge_in_decision kullanılmaz
        events.append(_decision(1, "IGNORE", "window"))
        self.assertEqual(rs.live_utterances(events)[2]["decision"], None)


if __name__ == "__main__":
    unittest.main()
