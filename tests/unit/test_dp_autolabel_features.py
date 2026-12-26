"""Otomatik etiket kuralları ve özelliklerde GELECEK SIZMAZ güvencesi.
Etiket geleceğe bakabilir; özellikler (modules/features.py, canlıdaki DecisionEngine
ve tiny'nin ortak fonksiyonu) yalnızca onset + W - lead'e kadarki bilgiyi kullanır."""

import math
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import _fakes  # noqa: F401
from config import SETTINGS
from data_pipeline import autolabel as al
from data_pipeline import backends, featurize as fz, synthetic
from data_pipeline.candidates import find_candidates
from data_pipeline.common import SR


def T(spk, a, b):
    return {"speaker": spk, "start": a, "end": b}


def C(onset, b_end, kind="overlap", main_end=5.0, overlap=None):
    return {"cand_id": 1, "onset_s": onset, "listener": "B", "main": "A", "kind": kind, "main_turn_start_s": 0.0,
            "main_turn_end_s": main_end, "listener_end_s": b_end,
            "overlap_s": overlap if overlap is not None else max(0.0, min(main_end, b_end) - onset)}


class TestRules(unittest.TestCase):
    def test_backchannel_when_main_continues(self):
        r = al.label(C(2.0, 2.4), [T("A", 0, 5), T("B", 2.0, 2.4)], "hı hı", 0.1, 2.0)
        self.assertEqual((r["label"], r["suspicious"]), ("backchannel", False))

    def test_interruption_when_floor_passes(self):
        turns = [T("A", 0, 2.4), T("B", 2.0, 4.5), T("A", 5.2, 7)]
        r = al.label(C(2.0, 4.5, main_end=2.4), turns, "dur bir dakika", 0.05, 3.0)
        self.assertEqual(r["label"], "interruption")

    def test_other_needs_empty_text_and_high_no_speech(self):
        turns = [T("A", 0, 2.0), T("B", 2.3, 2.7), T("A", 3.0, 5)]
        c = C(2.3, 2.7, kind="pause", main_end=2.0)
        self.assertEqual(al.label(c, turns, "", 0.9, 0.0)["label"], "other")
        self.assertEqual(al.label(c, turns, "  ... ", 0.9, 0.0)["label"], "other")  # harf yok = boş
        self.assertEqual(al.label(c, turns, "", 0.3, 0.0)["label"], "unclear")  # metin boş, olasılık düşük
        r = al.label(c, turns, "evet", 0.95, 0.0)  # yüksek no_speech_prob TEK BAŞINA yetmez
        self.assertEqual(r["label"], "backchannel")

    def test_suspicious_long_overlap_or_energy_only_for_backchannel(self):
        turns = [T("A", 0, 5), T("B", 2.0, 3.3)]
        self.assertTrue(al.label(C(2.0, 3.3), turns, "evet evet tabii", 0.1, 1.0)["suspicious"])  # 1,3 sn örtüşme
        r = al.label(C(2.0, 2.4), [T("A", 0, 5), T("B", 2.0, 2.4)], "hı", 0.1, 9.0)
        self.assertTrue(r["suspicious"])
        self.assertTrue(any("enerji" in x for x in r["reasons"]))
        turns = [T("A", 0, 2.4), T("B", 2.0, 4.5)]
        r = al.label(C(2.0, 4.5, main_end=2.4), turns, "dur", 0.1, 12.0)
        self.assertEqual((r["label"], r["suspicious"]), ("interruption", False))

    def test_energy_rise(self):
        audio = np.zeros(SR * 4, np.float32)
        audio[: 2 * SR] = 0.05
        audio[2 * SR : int(2.5 * SR)] = 0.5  # 20 dB artış
        self.assertAlmostEqual(al.energy_rise_db(audio, C(2.0, 2.5)), 20.0, places=1)


def _cands_and_inputs(seed=3):
    track, truth = synthetic.render_source(6, seed)
    audio = (track.ch["A"] + track.ch["B"]).astype(np.float32)
    turns = [dict(t, speaker="SPK_" + t["speaker"]) for t in track.turns]
    return audio, turns, [dict(w) for w in track.words], find_candidates(turns)


class _MemTiny(backends.SidecarTiny):
    def __init__(self, words):
        super().__init__()
        self._t._cache["mem"] = words


def _rows(audio, turns, words, cand):
    tiny = _MemTiny(words)
    ctx_tr = backends.SidecarTranscriber()
    ctx_tr._cache["mem"] = words
    t = cand["onset_s"]
    c0 = max(0.0, t - 8.0)
    ctx = ctx_tr.transcribe(audio[int(c0 * SR) : int(t * SR)], c0, "mem")["words"]
    probs = backends.EnergyVad().probs(audio)
    causal = {"cand_id": cand["cand_id"], "onset_s": t, "main": cand["main"]}
    return fz.candidate_rows(audio, probs, causal, turns, ctx, tiny, "mem")


def _same(a, b):
    """compute_ms (ölçülen hesap süresi) dışında tüm alanlar aynı mı (NaN = NaN)."""
    keys = [k for k in a if k != "compute_ms"]
    return a.keys() == b.keys() and all(
        (isinstance(a[k], float) and isinstance(b[k], float) and math.isnan(a[k]) and math.isnan(b[k])) or a[k] == b[k]
        for k in keys)


class TestNoLeak(unittest.TestCase):
    def test_future_audio_text_and_turns_do_not_change_features(self):
        audio, turns, words, cands = _cands_and_inputs()
        self.assertGreaterEqual(len(cands), 4)
        lead = SETTINGS.barge_in_decision_lead_ms
        rng = np.random.default_rng(0)
        for c in cands:
            base = _rows(audio, turns, words, c)
            cut_s = c["onset_s"] + (max(SETTINGS.decision_windows_ms) - lead) / 1000.0
            a2 = audio.copy()
            a2[int(np.ceil(cut_s * SR)) :] = rng.normal(0, 0.5, len(a2) - int(np.ceil(cut_s * SR)))  # gelecek ses
            # gelecek metin: kesimden önce BİTMEYEN her kelime değişir, kesimden sonra yeni kelime eklenir
            w2 = [dict(w, word="SIZINTI") if w["end"] > cut_s else w for w in words]
            w2.append({"start": cut_s + 0.01, "end": cut_s + 0.2, "word": "SIZINTI", "speaker": "B"})
            t2 = [dict(x, end=x["end"] + 3.0) if x["end"] > c["onset_s"] else x for x in turns]  # gelecek dönüşler
            t2.append(T("SPK_A", c["onset_s"] + 0.1, c["onset_s"] + 9.0))
            other = _rows(a2, t2, w2, c)
            for r1, r2 in zip(base, other):
                self.assertTrue(_same(r1, r2), (c["cand_id"], r1["window_ms"],
                                                {k: (r1[k], r2[k]) for k in r1 if k != 'compute_ms' and str(r1[k]) != str(r2[k])}))
            # ve test gerçekten bir şey yakalayabiliyor: kesimden ÖNCEKİ ses değişince özellik değişir
            a3 = audio.copy()
            i = int(c["onset_s"] * SR)
            a3[i : i + int(0.25 * SR)] *= 4.0
            self.assertFalse(all(_same(x, y) for x, y in zip(base, _rows(a3, turns, words, c))))

    def test_each_window_sees_only_its_own_past(self):
        """Pencere başına: onset + W - lead'den sonrası değişince W ve daha kısa pencerelerin satırları aynı."""
        audio, turns, words, cands = _cands_and_inputs()
        lead = SETTINGS.barge_in_decision_lead_ms
        rng = np.random.default_rng(1)
        for c in cands:
            base = _rows(audio, turns, words, c)
            for w in sorted(SETTINGS.decision_windows_ms)[:-1]:  # en büyüğü yukarıdaki testte
                cut_s = c["onset_s"] + (w - lead) / 1000.0
                a2 = audio.copy()
                a2[int(np.ceil(cut_s * SR)) :] = rng.normal(0, 0.5, len(a2) - int(np.ceil(cut_s * SR)))
                w2 = [dict(x, word="SIZINTI") if x["end"] > cut_s else x for x in words]
                other = _rows(a2, turns, w2, c)
                for r1, r2 in zip(base, other):
                    if r1["window_ms"] <= w:
                        self.assertTrue(_same(r1, r2), (c["cand_id"], w, r1["window_ms"]))

    def test_feature_step_passes_only_causal_candidate_fields(self):
        seen = []
        real = fz.candidate_rows

        def spy(audio, probs, cand, *a, **k):
            seen.append(set(cand))
            return real(audio, probs, cand, *a, **k)

        import tempfile

        from data_pipeline import steps
        from data_pipeline.sources import load_sources

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            synthetic.write_dataset_dir(root, n_sources=1, n_events=6)
            (src,), _ = load_sources(root)
            steps.prepare(root, src)
            steps.diarize(root, src, "fake")
            steps.candidates(root, src)
            steps.transcribe(root, src, "fake")
            with mock.patch.object(fz, "candidate_rows", spy), mock.patch.object(fz.ft, "extract", wraps=fz.ft.extract) as ex:
                steps.features(root, src, "fake")
        self.assertTrue(seen)
        self.assertTrue(all(s == {"cand_id", "onset_s", "main"} for s in seen))
        self.assertEqual(ex.call_count, len(seen) * len(SETTINGS.decision_windows_ms))  # modules/features.extract


class TestSharedCode(unittest.TestCase):
    def test_live_tiny_is_transcribe_partial(self):
        fake = mock.Mock()
        with mock.patch("modules.asr.ASR", return_value=fake):
            tiny = backends.LiveTiny()
            tiny.transcribe(np.zeros(8000, np.float32), 1.0)
        self.assertEqual(fake.transcribe_partial.call_count, 2)  # ısınma + çağrı
        fake.transcribe_detailed.assert_not_called()

    def test_context_from_prefix_only(self):
        words = [{"start": 0.0, "end": 0.3, "word": "Hangi"}, {"start": 0.4, "end": 0.7, "word": "gün"},
                 {"start": 0.8, "end": 1.1, "word": "uygun?"}]
        ctx = fz.build_context(0.75, "A", words, [T("A", 0, 1.1)])
        self.assertEqual((ctx.current_spoken, ctx.spoken_words), ("Hangi gün", 2))
        self.assertTrue(ctx.current_is_question)  # "hangi": yalnızca söylenen kısımdan
        ctx2 = fz.build_context(1.5, "A", words + [{"start": 1.2, "end": 1.4, "word": "Peki"}], [T("A", 0, 1.6)])
        self.assertEqual(ctx2.prev_sentence, "Hangi gün uygun?")
        self.assertTrue(ctx2.prev_is_question)


if __name__ == "__main__":
    unittest.main()
