"""Otomatik etiket (zayıf denetim). Etiket GELECEĞE BAKABİLİR (adayın sonunu,
ana konuşmacının sonra ne yaptığını görür); özellikler bakamaz (featurize.py).

Kurallar (önerideki İP1):
  other:        dinleyici parçasının metni BOŞ (harf yok) VE no_speech_prob >= OTHER_NSP.
                Yüksek no_speech_prob TEK BAŞINA yetmez; metin boş ama olasılık düşükse "unclear".
  interruption: söz geçer: dinleyici, ana konuşmacının son sesinden sonra en az HOLD_S konuşur.
  backchannel:  ilk konuşan sürdürür: dinleyici dönüşünün sonunda ana konuşmacı konuşuyor
                ya da CONTINUE_S içinde yeniden başlıyor.
  unclear:      hiçbiri (eğitime girmez).
Şüpheli (yalnızca backchannel; başarısız söz kesme girişimi riski): örtüşme > LONG_OVERLAP_S
ya da karışık ses enerjisi ana konuşmacının onset öncesi son 0,5 sn'sine göre >= ENERGY_RISE_DB.
Şüpheliler eğitimde düşük ağırlık alır ve öncelikli incelenir.
"""

import math

import numpy as np

from data_pipeline.audio import segment
from data_pipeline.candidates import merge_turns
from modules.textproc import collapse_repeats

OTHER_NSP = 0.6
HOLD_S = 1.0
CONTINUE_S = 1.0
LONG_OVERLAP_S = 1.0
ENERGY_RISE_DB = 6.0
REF_S = 0.5


def _db(x: np.ndarray) -> float:
    return 20 * math.log10(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-9) if len(x) else math.nan


def energy_rise_db(audio: np.ndarray, cand: dict) -> float:
    """Dinleyici parçasının (en fazla 1 sn) enerjisi - ana konuşmacının onset'ten önceki son REF_S'si."""
    t = cand["onset_s"]
    ref_end = t if cand["kind"] == "overlap" else cand["main_turn_end_s"]
    ref = segment(audio, ref_end - REF_S, ref_end)
    seg = segment(audio, t, min(cand["listener_end_s"], t + 1.0))
    return _db(seg) - _db(ref)


def label(cand: dict, turns: list, listener_text: str, no_speech_prob: float, rise_db: float) -> dict:
    turns = merge_turns(turns)
    t, b_end, main = cand["onset_s"], cand["listener_end_s"], cand["main"]
    out = {"cand_id": cand["cand_id"], "suspicious": False, "reasons": []}
    has_text = bool(collapse_repeats(listener_text or "")[0])
    if not has_text:
        if no_speech_prob is not None and no_speech_prob >= OTHER_NSP:
            return {**out, "label": "other", "reasons": [f"metin boş, no_speech_prob {no_speech_prob:.2f}"]}
        return {**out, "label": "unclear", "reasons": [f"metin boş ama no_speech_prob {no_speech_prob:.2f} < {OTHER_NSP}"]}
    mains = [x for x in turns if x["speaker"] == main]
    during = [x for x in mains if x["start"] < b_end and x["end"] > t]
    last_main_end = max([x["end"] for x in during if x["end"] <= b_end] or [cand["main_turn_end_s"]])
    takes_floor = not any(x["start"] <= b_end <= x["end"] for x in mains) and b_end - last_main_end >= HOLD_S
    main_continues = any(x["start"] <= b_end + CONTINUE_S and x["end"] >= b_end - 0.05 for x in mains)
    if takes_floor:
        return {**out, "label": "interruption", "reasons": [f"dinleyici ana konuşmacıdan sonra {b_end - last_main_end:.2f} sn sürdü"]}
    if not main_continues:
        return {**out, "label": "unclear", "reasons": ["söz geçmedi ama ana konuşmacı da sürdürmedi"]}
    reasons = ["ana konuşmacı sürdürdü"]
    if cand.get("overlap_s", 0.0) > LONG_OVERLAP_S:
        reasons.append(f"örtüşme {cand['overlap_s']:.2f} sn > {LONG_OVERLAP_S}")
    if rise_db is not None and not math.isnan(rise_db) and rise_db >= ENERGY_RISE_DB:
        reasons.append(f"enerji artışı {rise_db:.1f} dB >= {ENERGY_RISE_DB}")
    return {**out, "label": "backchannel", "suspicious": len(reasons) > 1, "reasons": reasons}
