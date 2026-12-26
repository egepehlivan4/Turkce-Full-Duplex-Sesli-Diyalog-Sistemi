"""tools/collect_session.py: plan kuralları, yönerge bağlama ve sahte
bileşenlerle kısa bir kayıt (çıktısı replay ile çalışır). Donanımsız, modelsiz."""

import contextlib
import csv
import io
import sys
import tempfile
import threading
import time
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import collect_session as cs  # noqa: E402
import replay_session as rs  # noqa: E402
from _fakes import FakeSpeaker, ResourceMonitor  # noqa: E402
from modules.context import is_question  # noqa: E402
from modules.controller import SessionLogger, SessionRecorder  # noqa: E402
from test_replay import EnergyVAD  # noqa: E402

VAD_CFG = SimpleNamespace(vad_threshold=0.5, vad_min_speech_ms=250, vad_min_silence_ms=500)


def _durations(passages, per_char=0.07):
    return {(p, j): max(1.0, len(t) * per_char) for p, s in enumerate(passages) for j, t in enumerate(s)}


class TestPrompts(unittest.TestCase):
    def test_prompt_file(self):
        passages = cs.load_passages(cs.PROMPTS_PATH)
        self.assertGreaterEqual(len(passages), 40)
        self.assertEqual(len({tuple(p) for p in passages}), len(passages))  # hepsi farklı
        for p in passages:
            self.assertTrue(3 <= len(p) <= 5, p)
            self.assertTrue(any(is_question(s) for s in p), p)
            self.assertTrue(any(not is_question(s) for s in p), p)
        mid = sum(1 for p in passages for j in range(len(p) - 1) if is_question(p[j]))
        self.assertGreaterEqual(mid, 40)  # SORUYU CEVAPLA fırsatı (sorudan sonra asistan devam ediyor)


class TestPlan(unittest.TestCase):
    def setUp(self):
        self.passages = cs.load_passages(cs.PROMPTS_PATH)
        self.durations = _durations(self.passages)

    def test_plan_rules(self):
        plan = cs.plan_session(self.passages, self.durations, 40, seed=7)
        self.assertEqual(len(plan.cues), 40)
        self.assertEqual(plan.unfilled, {})
        self.assertEqual(Counter(c.kind for c in plan.cues), Counter(cs.split_quotas(40)))
        self.assertTrue(4 * 60 <= plan.est_duration_s <= 18 * 60, plan.est_duration_s)  # 40 yönerge (dilim kuralıyla 100 seedde 8,3-16,1 dk)
        # zaman çizelgesini yeniden kur
        starts, t = {}, 0.0
        for pos, p in enumerate(plan.order):
            for j in range(len(self.passages[p])):
                starts[(pos, j)] = t
                t += self.durations[(p, j)] + cs.SENTENCE_PAUSE_S
            t += cs.PASSAGE_PAUSE_S
        times = [starts[(c.position, c.sentence)] + c.offset_s for c in plan.cues]
        self.assertEqual(times, sorted(times))
        self.assertGreaterEqual(min(b - a for a, b in zip(times, times[1:])), cs.MIN_GAP_S - 1e-6)
        for c, ct in zip(plan.cues, times):
            p = plan.order[c.position]
            sentences = self.passages[p]
            # asistan AYNI metinde (turda) en az TAIL_S daha konuşur; metinler arası boşluk sayılmaz
            last = len(sentences) - 1
            end_of_passage = starts[(c.position, last)] + self.durations[(p, last)]
            self.assertGreaterEqual(end_of_passage - ct, cs.TAIL_S - 1e-6)
            self.assertEqual(c.sentence_text, sentences[c.target_sentence])
            self.assertLessEqual(c.sentence, c.target_sentence)  # yönerge hedef cümlede ya da öncesinde
            self.assertLessEqual(c.offset_s, self.durations[(p, c.sentence)] + 1e-6)
            # beklenen tepki anı hedef dilimin içinde
            r = ct + cs.REACTION_S - starts[(c.position, c.target_sentence)]
            lo, hi = cs.SLICES[c.target_slice]
            d = self.durations[(p, c.target_sentence)]
            self.assertTrue(lo * d - 1e-3 <= r <= hi * d + 1e-3, (c, r, d))
            if c.kind == "answer":
                self.assertTrue(c.target_sentence > 0 and is_question(sentences[c.target_sentence - 1]))
                self.assertGreaterEqual(ct, starts[(c.position, c.target_sentence)] - cs.ANSWER_LEAD_S - 1e-6)
        for kind in ("backchannel", "interrupt"):
            contexts = {c.sentence_is_question for c in plan.cues if c.kind == kind}
            self.assertEqual(contexts, {True, False}, kind)  # bağlam cevabı ele vermesin
            self.assertIn(True, {c.prev_is_question for c in plan.cues if c.kind == kind}, kind)  # sorudan sonra da
        for kind, n in cs.split_quotas(40).items():  # her türde dilimler eşit planlanır
            self.assertEqual(Counter(c.target_slice for c in plan.cues if c.kind == kind), Counter(cs.split_slices(n)), kind)

    def test_expected_positions_balanced_across_kinds(self):
        """Tepki REACTION_S sonra gelirse gerçekleşen yer türler arasında dengeli
        (20261225_215525: geri bildirim hep cümle başında, cevap hep ilerisinde)."""
        for seed in range(10):
            plan = cs.plan_session(self.passages, self.durations, cs.DEFAULT_CUES, seed=seed)
            segments, t = [], 0.0
            starts = {}
            for pos, p in enumerate(plan.order):
                for j in range(len(self.passages[p])):
                    starts[(pos, j)] = t
                    segments.append({"start_s": t, "duration_ms": self.durations[(p, j)] * 1000.0})
                    t += self.durations[(p, j)] + cs.SENTENCE_PAUSE_S
                t += cs.PASSAGE_PAUSE_S
            samples = []
            for c in plan.cues:
                onset = starts[(c.position, c.sentence)] + c.offset_s + cs.REACTION_S
                frac, ms = cs.sentence_position(segments, onset)
                self.assertEqual(cs.realized_slice(frac), c.target_slice, (seed, c))
                samples.append({"cue_type": c.kind, "frac": frac, "ms": ms})
            rows, warnings = cs.position_table(samples, max_median_gap_ms=1500.0)
            self.assertEqual([w for w in warnings if "dilimi" in w], [], seed)
            self.assertTrue(all(r["erken"] == r["orta"] == r["gec"] == 2 for r in rows), (seed, rows))

    def test_position_table_warns_on_imbalance(self):
        # 20261225_215525'e benzer: geri bildirim hep erken, cevap hep geç
        samples = ([{"cue_type": "backchannel", "frac": 0.1, "ms": 400.0}] * 5
                   + [{"cue_type": "answer", "frac": 0.8, "ms": 2600.0}] * 5
                   + [{"cue_type": "other", "frac": None, "ms": None}])
        rows, warnings = cs.position_table(samples)
        self.assertEqual(rows[0]["erken"], 5)
        self.assertEqual(rows[3]["cumle_disi"], 1)
        self.assertTrue(any("erken dilimi dengesiz" in w for w in warnings))
        self.assertTrue(any("medyan farkı" in w for w in warnings))
        self.assertTrue(any("az örnek" in w for w in warnings))
        self.assertIn("UYARI", cs.format_position_table(rows, warnings))
        balanced = [{"cue_type": k, "frac": f, "ms": f * 3000} for k in cs.CUE_KINDS for f in (0.2, 0.5, 0.8)]
        self.assertEqual(cs.position_table(balanced)[1], [])

    def test_tail_not_bridged_by_next_passage(self):
        # 20261225_215525: yönerge metnin sonuna yakın, tepki metinler arası boşluğa düştü.
        # İki metin: birincisi 2 cümle (2 sn + 2 sn). Yönerge ancak 1. metnin ilk cümlesinde,
        # kalan >= 3.5 sn olacak kadar erken çıkabilir; 2. cümlede çıkamaz.
        passages = [["Birinci bilgi cümlesi.", "İkinci bilgi cümlesi."], ["Üçüncü cümle.", "Dördüncü cümle."]]
        durations = {(p, j): 2.0 for p in range(2) for j in range(2)}
        for seed in range(30):
            plan = cs.plan_session(passages, durations, 2, seed=seed, min_gap_s=0.0)
            for c in plan.cues:
                remaining = 2.0 - c.offset_s + (2.0 + cs.SENTENCE_PAUSE_S if c.sentence == 0 else 0.0)
                self.assertEqual(c.sentence, 0, (seed, c))
                self.assertGreaterEqual(remaining, cs.TAIL_S - 1e-6)
        # 1. cümle de kısa olsaydı (toplam < 3.5 sn) hiç yönerge çıkmazdı; eskiden sonraki metin sayılıyordu
        short = {(p, j): 1.5 for p in range(2) for j in range(2)}
        plan = cs.plan_session(passages, short, 2, seed=0, min_gap_s=0.0, max_rounds=1)
        self.assertEqual(plan.cues, [])
        self.assertEqual(sum(plan.unfilled.values()), 2)

    def test_default_cues_balanced(self):
        self.assertEqual(cs.split_quotas(cs.DEFAULT_CUES), {k: 6 for k in cs.CUE_KINDS})
        self.assertEqual(cs.split_quotas(26), {"backchannel": 7, "interrupt": 7, "answer": 6, "other": 6})
        self.assertEqual(sum(cs.split_quotas(3).values()), 3)
        plan = cs.plan_session(self.passages, self.durations, cs.DEFAULT_CUES, seed=1)
        self.assertEqual(Counter(c.kind for c in plan.cues), Counter({k: 6 for k in cs.CUE_KINDS}))
        self.assertEqual(plan.unfilled, {})
        for seed in range(30):  # az yönergede de bağlam cevabı ele vermez: her tür iki bağlamda
            plan = cs.plan_session(self.passages, self.durations, cs.DEFAULT_CUES, seed=seed)
            self.assertEqual(plan.unfilled, {}, seed)
            for kind in ("backchannel", "interrupt"):
                self.assertEqual({c.sentence_is_question for c in plan.cues if c.kind == kind}, {True, False},
                                 (seed, kind))

    def test_seed_reproducible(self):
        a = cs.plan_session(self.passages, self.durations, 40, seed=3)
        b = cs.plan_session(self.passages, self.durations, 40, seed=3)
        c = cs.plan_session(self.passages, self.durations, 40, seed=4)
        self.assertEqual((a.order, a.cues), (b.order, b.cues))
        self.assertNotEqual(a.cues, c.cues)


class TestResolve(unittest.TestCase):
    def test_bound_no_response_overlap(self):
        u = lambda utt, on, end: {"utt": utt, "onset_s": on, "onset_ms": on * 1000, "end_s": end}  # noqa: E731
        self.assertEqual(cs.resolve_cue(10.0, [u(1, 5.0, 6.0), u(2, 10.4, 11.0), u(3, 11.0, 12.0)])[1]["utt"], 2)
        self.assertEqual(cs.resolve_cue(10.0, [u(1, 13.5, 14.0)]), ("no_response", None))
        self.assertEqual(cs.resolve_cue(10.0, [u(1, 9.5, 10.5), u(2, 11.0, 12.0)]), ("overlap", None))
        self.assertEqual(cs.resolve_cue(10.0, [u(1, 9.5, None)]), ("overlap", None))  # hâlâ konuşuyor
        self.assertEqual(cs.resolve_cue(10.0, [u(1, 13.0, 14.0)])[0], "bound")  # tam 3 sn sınırı


class _CueMic:
    """20 ms chunk'lar; yönerge görülünce (display) türüne göre 0.25 sn sonra
    0.5 sn ses (ÖKSÜR yönergesine yanıt yok -> no_response)."""

    sample_rate = 16000
    overflow_count = 0

    def __init__(self):
        self.last_chunk_time = None
        self._bursts = []
        self._lock = threading.Lock()
        self._t0 = None
        self._n = 0

    def respond(self, text: str):
        if "#" not in text or "ÖKSÜR" in text.replace("  ", ""):
            return
        if True:
            now = time.perf_counter()
            with self._lock:
                self._bursts.append((now + 0.25, now + 0.75))

    def start(self):
        self._t0 = time.perf_counter()

    def stop(self):
        pass

    def read_chunk(self, timeout=None):
        target = self._t0 + (self._n + 1) * 0.02
        delay = target - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        self._n += 1
        now = time.perf_counter()
        self.last_chunk_time = now
        with self._lock:
            loud = any(a <= now - 0.01 <= b for a, b in self._bursts)
        return np.full(320, 0.3 if loud else 0.002, dtype=np.float32)


class TestCollectorRun(unittest.TestCase):
    def test_short_session_binds_cues_and_replays(self):
        passages = [["Bir bilgi cümlesi.", "Saat kaç oldu?", "Devam ediyoruz."], ["İkinci metin.", "Bitti mi?", "Son."]]
        sr = 22050
        audio = {(p, j): (np.zeros(int(1.2 * sr), dtype=np.float32), sr) for p in range(2) for j in range(3)}
        plan = cs.Plan(
            order=[0, 1],
            cues=[
                cs.PlannedCue(1, 0, 0, 0.2, "backchannel", passages[0][0], False),
                cs.PlannedCue(2, 0, 2, 0.1, "answer", passages[0][2], False),
                cs.PlannedCue(3, 1, 1, 0.1, "other", passages[1][1], True),
            ],
            est_duration_s=8.0,
            unfilled={},
        )
        mic = _CueMic()
        shown = []

        def display(text):
            shown.append(text)
            mic.respond(text)

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            logger = SessionLogger("20990101_000000", sessions_dir=tmp)
            collector = cs.Collector(
                passages, plan, audio, mic, EnergyVAD(VAD_CFG), FakeSpeaker(ResourceMonitor()), logger,
                SessionRecorder(), labels_dir=tmp / "labels", display=display, window_s=1.0, grace_s=0.4,
                passage_pause_s=0.3, session_extra={"seed": 0}, read_commands=False,
            )
            results = collector.run()
            self.assertEqual(results, Counter({"bound": 2, "no_response": 1}))
            with open(tmp / "labels" / "20990101_000000_yonerge.csv", encoding="utf-8") as f:
                labels = list(csv.DictReader(f))
            self.assertEqual([(r["label"], r["cue_type"]) for r in labels],
                             [("backchannel", "backchannel"), ("interruption", "answer")])
            events = rs.load_events(tmp / "20990101_000000.jsonl")
            start = events[0]
            self.assertEqual((start["event"], start["strategy"], start["mode"]), ("session_start", "never", "collect"))
            self.assertEqual(len([e for e in events if e["event"] == "cue_shown"]), 3)
            self.assertTrue(any("SORUYU CEVAPLA" in s.replace("  ", "") for s in shown))
            # Çıktı replay ile çalışır: SPEAK örnekleri canlı konuşmalarla eşleşir.
            with contextlib.redirect_stdout(io.StringIO()):
                rows = rs.main([str(tmp / "20990101_000000"), "--strategy", "never", "--asr", "none",
                                "--out", str(tmp / "rep")], vad_factory=EnergyVAD)
            speak = {r["live_utt"]: r for r in rows if r["phase"] == "speak"}
            for label in labels:
                row = speak[int(label["utt"])]
                self.assertEqual((row["decision"], rs.live_match(row), row["truncated"]), ("IGNORE", "same", False))


class TestInvalidate(unittest.TestCase):
    def test_last_sample_invalidated(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            logger = SessionLogger("20990101_000001", sessions_dir=tmp)
            c = cs.Collector([["a"]], cs.Plan([0], [], 1.0, {}), {}, _CueMic(), EnergyVAD(VAD_CFG),
                             FakeSpeaker(ResourceMonitor()), logger, SessionRecorder(), labels_dir=tmp,
                             display=lambda s: None, read_commands=False)
            for i in (1, 2):
                c._samples.append({"session": c.session, "utt": i, "onset_ms": i * 100.0, "label": "other",
                                   "labeler": cs.LABELER, "cue_id": i, "cue_type": "other", "invalid": False})
            c._invalidate_requests = 1
            c._handle_invalidate()
            with open(c.labels_path, encoding="utf-8") as f:
                self.assertEqual([r["utt"] for r in csv.DictReader(f)], ["1"])
            logger.close()


if __name__ == "__main__":
    unittest.main()
