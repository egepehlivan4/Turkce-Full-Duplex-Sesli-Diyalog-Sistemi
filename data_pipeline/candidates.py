"""Örtüşme / duraksama adayları (saf fonksiyonlar).

Girdi: konuşmacı ayrıştırmanın EXCLUSIVE OLMAYAN dönüşleri (aynı anda iki
konuşmacı olabilir). Aynı konuşmacının MERGE_GAP_S'den kısa boşluklu
dönüşleri birleştirilir.

Aday = dinleyicinin (B) bir dönüşünün başlangıcı (onset), ana konuşmacı (A)
o an en az MIN_MAIN_S konuşmuşken:
  overlap: onset anında A konuşuyor (örtüşme),
  pause:   onset, A'nın iki dönüşü arasındaki PAUSE_MAX_S'den kısa bir
           duraksamaya düşüyor ve o an kimse konuşmuyor.
Bu, canlı sistemde "asistan konuşurken (cümle arası boşluk dahil) gelen
kullanıcı sesi"nin karşılığıdır. Adayın gelecekteki alanları (dinleyici
dönüşünün sonu, A'nın dönüş sonu) YALNIZCA otomatik etikette kullanılır;
özellikler bunları okumaz.
"""

MERGE_GAP_S = 0.25
MIN_MAIN_S = 1.0
PAUSE_MAX_S = 1.5
MIN_LISTENER_S = 0.1  # bundan kısa dinleyici dönüşü ayrıştırma gürültüsü sayılır


def merge_turns(turns: list, gap: float = MERGE_GAP_S) -> list:
    """Konuşmacı başına, aradaki boşluk gap'ten kısa dönüşleri birleştirir; başlangıca göre sıralı."""
    out = []
    for spk in sorted({t["speaker"] for t in turns}):
        mine = sorted((t for t in turns if t["speaker"] == spk), key=lambda t: t["start"])
        cur = None
        for t in mine:
            if cur is not None and t["start"] - cur["end"] < gap:
                cur["end"] = max(cur["end"], t["end"])
            else:
                if cur is not None:
                    out.append(cur)
                cur = {"speaker": spk, "start": float(t["start"]), "end": float(t["end"])}
        if cur is not None:
            out.append(cur)
    return sorted(out, key=lambda t: (t["start"], t["speaker"]))


def _main_speaking(turns: list, listener: str, t: float):
    """t anında konuşan ve en az MIN_MAIN_S'dir konuşan, dinleyici olmayan dönüş (en uzun konuşan)."""
    active = [x for x in turns if x["speaker"] != listener and x["start"] <= t - MIN_MAIN_S and x["end"] > t]
    return max(active, key=lambda x: t - x["start"]) if active else None


def _main_pausing(turns: list, listener: str, t: float):
    """t, bir konuşmacının iki dönüşü arasındaki kısa duraksamada mı: (önceki, sonraki) dönüş."""
    if any(x["start"] <= t < x["end"] for x in turns if x["speaker"] != listener):
        return None
    best = None
    for prev in turns:
        if prev["speaker"] == listener or prev["end"] > t or prev["end"] - prev["start"] < MIN_MAIN_S:
            continue
        nxt = [x for x in turns if x["speaker"] == prev["speaker"] and x["start"] > t]
        if not nxt:
            continue
        nxt = min(nxt, key=lambda x: x["start"])
        if nxt["start"] - prev["end"] <= PAUSE_MAX_S and (best is None or prev["end"] > best[0]["end"]):
            best = (prev, nxt)
    return best


def find_candidates(turns: list) -> list:
    turns = merge_turns(turns)
    out = []
    for b in turns:
        if b["end"] - b["start"] < MIN_LISTENER_S:
            continue
        t = b["start"]
        a = _main_speaking(turns, b["speaker"], t)
        if a is not None:
            out.append({"onset_s": t, "listener": b["speaker"], "main": a["speaker"], "kind": "overlap",
                        "main_turn_start_s": a["start"], "main_turn_end_s": a["end"], "listener_end_s": b["end"],
                        "overlap_s": round(min(a["end"], b["end"]) - t, 4)})
            continue
        p = _main_pausing(turns, b["speaker"], t)
        if p is not None:
            prev, nxt = p
            out.append({"onset_s": t, "listener": b["speaker"], "main": prev["speaker"], "kind": "pause",
                        "main_turn_start_s": prev["start"], "main_turn_end_s": prev["end"],
                        "listener_end_s": b["end"], "overlap_s": 0.0, "main_resume_s": nxt["start"]})
    out.sort(key=lambda c: c["onset_s"])
    for i, c in enumerate(out, start=1):
        c["cand_id"] = i
    return out
