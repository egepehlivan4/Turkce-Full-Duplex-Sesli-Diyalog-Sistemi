"""Özellikler: canlı ve çevrimdışıyla AYNI kod (modules.decision.DecisionEngine ->
modules.features.extract). Karar tiny'si canlıdaki ASR.transcribe_partial
(backends.LiveTiny); VAD canlıdaki gibi 20 ms chunk'larla tüm kayıt boyunca akar.

GELECEK SIZMAZ (test_dp_autolabel_features.TestNoLeak):
- motora en fazla onset + max(W) - lead'e kadar ses verilir; VAD olasılıkları nedensel;
- tiny yalnızca [onset - preroll, onset + at] sesini görür; sonucu sanal saatte
  at + TINY_LATENCY_MS'de hazır olur (motor, pencere anında bitmemişi kullanmaz);
- bağlam yalnızca onset'e kadar biten kelimelerden ve onset'te KIRPILMIŞ
  konuşmacı dönüşlerinden kurulur; adayın sonu (listener_end_s) okunmaz.
Doğal veri farkı: ctx_current_is_question canlıda TTS cümlesinin tamamından,
burada yalnızca onset'e kadar söylenen kısmından hesaplanır (bütünü bilinmez).
"""

import math

import numpy as np

from data_pipeline.common import SETTINGS, SR
from modules import features as ft
from modules.context import AssistantContext, is_question
from modules.decision import AsrAttempt, DecisionEngine

TINY_LATENCY_MS = 150.0  # replay --asr-latency-ms varsayılanı (ölçülen medyan ~120 ms, bkz. OLCUM)
LEAD_IN_S = 2.0  # motora onset'ten önce verilen ses (pre_audio 0,5 sn için yeterli)
TURN_GAP_S = 1.5  # ana konuşmacının kelimeleri arasında bundan uzun boşluk = yeni dönüş (prev_sentence taşınmaz)
_FINAL = (".", "?", "!", "…")


def build_context(onset_s: float, main: str, context_words: list, turns: list) -> AssistantContext:
    """Onset anındaki ana konuşmacı bağlamı (canlıdaki AssistantContext karşılığı)."""
    clipped = [dict(x, end=min(x["end"], onset_s)) for x in turns if x["start"] < onset_s]

    def speaker_of(w):
        mid = (w["start"] + w["end"]) / 2
        hits = [x["speaker"] for x in clipped if x["start"] <= mid <= x["end"]]
        return hits[0] if len(set(hits)) == 1 else None  # iki konuşmacı aynı anda: belirsiz, kullanılmaz

    words = [w for w in context_words if w["end"] <= onset_s + 1e-6 and speaker_of(w) == main]
    for i in range(len(words) - 1, 0, -1):  # yalnızca ana konuşmacının son dönüşü
        if words[i]["start"] - words[i - 1]["end"] > TURN_GAP_S:
            words = words[i:]
            break
    sentences, cur = [], []
    for w in words:
        cur.append(w)
        if w["word"].strip().endswith(_FINAL):
            sentences.append(cur)
            cur = []
    main_active = any(x["speaker"] == main and x["start"] <= onset_s <= x["end"] + 1e-6 for x in clipped)
    prev = " ".join(w["word"] for w in sentences[-1]) if sentences else None
    current = " ".join(w["word"] for w in cur)
    if cur:
        since = (onset_s - cur[0]["start"]) * 1000.0
    elif main_active and sentences:
        since = (onset_s - sentences[-1][-1]["end"]) * 1000.0  # yeni cümle başladı, kelimesi henüz bitmedi
    else:
        since = None
    return AssistantContext(prev, current, len(cur), since, bool(prev) and is_question(prev), is_question(current))


def candidate_rows(audio: np.ndarray, vad_probs: list, cand: dict, turns: list, context_words: list,
                   tiny, source_path, windows=None) -> list:
    """Bir aday x pencereler -> özellik satırları (train_classifier dataset.csv biçimi)."""
    windows = tuple(windows or SETTINGS.decision_windows_ms)
    lead = float(SETTINGS.barge_in_decision_lead_ms)
    onset_s = float(cand["onset_s"])
    seg0 = max(0.0, onset_s - LEAD_IN_S)
    o = (onset_s - seg0) * 1000.0  # motor saatinde onset
    eng = DecisionEngine(SR, windows_ms=windows, vad_threshold=SETTINGS.vad_threshold,
                         asr_at_ms=SETTINGS.decision_asr_at_ms, buffer_s=10.0, lead_ms=lead)
    cut_max = o + max(windows) - lead
    a, b = int(round(seg0 * SR)), int(round((seg0 + cut_max / 1000.0) * SR))
    clip = audio[a:b]
    for i in range(0, len(clip), 320):
        chunk = clip[i : i + 320]
        eng.push_audio(chunk, arrival_s=(i + len(chunk)) / SR)  # sanal saat = ses saati
    for end_ms, p in vad_probs:
        e = end_ms - seg0 * 1000.0
        if 0.0 < e <= cut_max + 1e-6:
            eng.push_vad(e, p)
    eng.begin(cand["cand_id"], o, start_ms=o + SETTINGS.vad_min_speech_ms)
    pre = SETTINGS.decision_asr_preroll_ms / 1000.0
    for at in SETTINGS.decision_asr_at_ms:
        if at > max(windows) - lead:
            continue
        start = max(0.0, onset_s - pre)
        r = tiny.transcribe(audio[int(round(start * SR)) : int(round((onset_s + at / 1000.0) * SR))], start, source_path)
        ready = (o + at) / 1000.0
        eng.add_asr(AsrAttempt(float(at), r.text, r.no_speech_prob, r.avg_logprob, TINY_LATENCY_MS,
                               ready, ready + TINY_LATENCY_MS / 1000.0))
    ctx = build_context(onset_s, cand["main"], context_words, turns)
    rows = []
    for w in windows:
        snap = eng.snapshot(w, ctx)
        f = ft.extract(snap)
        rows.append({
            "utt": cand["cand_id"], "window_ms": float(w), "onset_ms": round(onset_s * 1000.0, 1),
            "start_ms": round((seg0 * 1000.0) + o + SETTINGS.vad_min_speech_ms, 1),
            "cut_ms": round(snap.end_ms - snap.onset_ms, 1), "voiced_ms": round(snap.voiced_ms, 1),
            "compute_ms": round(f.compute_ms, 3), "ctx_prev_sentence": ctx.prev_sentence or "",
            "ctx_current_spoken": ctx.current_spoken or "", "asr_text": snap.asr.text if snap.asr else "",
            "asr_available": int(snap.asr is not None), **f.values,
        })
    return rows


def to_json_row(r: dict) -> dict:
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()}


def from_json_row(r: dict) -> dict:
    return {k: (math.nan if v is None and k in ft.FEATURE_SETS["y5"] else v) for k, v in r.items()}
