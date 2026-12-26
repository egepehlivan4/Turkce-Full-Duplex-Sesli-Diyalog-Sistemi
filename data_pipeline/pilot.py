"""Pilot raporu: ayrı kanallı kayıtta TEMİZ (konuşmacı başına kanal) ile KARIŞIK
(tek kanal + konuşmacı ayrıştırma) karşılaştırması.

  aday bulma   : temiz kanallardaki VAD dönüşlerinden bulunan adaylar referans;
                 karışıktan bulunanların kesinliği / duyarlılığı (onset ±MATCH_S, aynı dinleyici)
  özellik farkı: eşleşen adaylarda W750 özellikleri, temiz dinleyici kanalı vs karışık ses
                 (canlıda mikrofon yalnızca kullanıcıyı duyar: temiz kanal canlıya daha yakın)
  etiket uyumu : aynı kurallarla temiz ve karışık otomatik etiket (uyum, Cohen kappa)
  saat tahmini : ölçülen işlem süreleri / ses saati x hedef saat; elle etiketleme için
                 örnek başına süre bir VARSAYIMDIR (--label-s), ölçüm değildir
Sonuç data/pilot/pilot.md + pilot.json.
"""

import math
import statistics
import sys
from pathlib import Path

import numpy as np

from data_pipeline import audio as au
from data_pipeline import autolabel as al
from data_pipeline import backends, featurize as fz
from data_pipeline.candidates import find_candidates
from data_pipeline.common import SETTINGS, SR, atomic_write_text, data_dir, read_json, write_json
from data_pipeline.steps import paths
from modules import features as ft

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import evaluate as ev  # noqa: E402

MATCH_S = 0.3
TARGET_HOURS = 20.0
TEST_N, KAPPA_N = 300, 100


def vad_turns(probs: list, speaker: str, threshold: float = None, min_speech_ms: float = 100.0,
              min_silence_ms: float = 200.0) -> list:
    """VAD olasılıklarından dönüşler (histerezis: kısa sesler ve kısa boşluklar yutulur)."""
    threshold = SETTINGS.vad_threshold if threshold is None else threshold
    turns, start, last_on = [], None, None
    for end_ms, p in probs:
        if p >= threshold:
            if start is None:
                start = end_ms - 32.0
            last_on = end_ms
        elif start is not None and end_ms - last_on >= min_silence_ms:
            if last_on - start >= min_speech_ms:
                turns.append({"speaker": speaker, "start": start / 1000.0, "end": last_on / 1000.0})
            start = None
    if start is not None and last_on - start >= min_speech_ms:
        turns.append({"speaker": speaker, "start": start / 1000.0, "end": last_on / 1000.0})
    return turns


def speaker_map(mixed_turns: list, clean_turns: list) -> dict:
    """Ayrıştırma etiketi -> kanal, BİRE BİR: toplam zaman örtüşmesi en büyük çiftten başlayarak
    (örtüşen konuşmada bir etiketin iki kanala da değmesi eşlemeyi bozmasın)."""
    scores = {}
    for m in mixed_turns:
        for c in clean_turns:
            ov = min(m["end"], c["end"]) - max(m["start"], c["start"])
            if ov > 0:
                key = (m["speaker"], c["speaker"])
                scores[key] = scores.get(key, 0.0) + ov
    out, used = {}, set()
    for (spk, ch), _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0])):
        if spk not in out and ch not in used:
            out[spk] = ch
            used.add(ch)
    return out


def match(mixed: list, clean: list, mapping: dict) -> list:
    """[(karışık aday, temiz aday)]; her temiz aday en fazla bir kez (en yakın onset)."""
    pairs, used = [], set()
    for m in mixed:
        best = None
        for i, c in enumerate(clean):
            if i in used or mapping.get(m["listener"]) != c["listener"]:
                continue
            d = abs(m["onset_s"] - c["onset_s"])
            if d <= MATCH_S and (best is None or d < best[0]):
                best = (d, i)
        if best is not None:
            used.add(best[1])
            pairs.append((m, clean[best[1]]))
    return pairs


def _source_pilot(root: Path, src, backend: str) -> dict:
    p = paths(root, src.source_id)
    prep = read_json(p["prepare"])
    if not prep["channels"]:
        return None
    vad = backends.make("vad", backend)
    tr = backends.make("transcriber", backend)
    tiny = backends.make("tiny", backend)
    chans = [au.read_wav16k(p["dir"] / name) for name in prep["channels"]]
    ch_probs = [vad.probs(x) for x in chans]
    clean_turns = [t for i, pr in enumerate(ch_probs) for t in vad_turns(pr, f"CH{i}")]
    clean = find_candidates(clean_turns)
    mixed = read_json(p["cands"])["candidates"]
    mixed_turns = read_json(p["diar"])["turns"]
    mapping = speaker_map(mixed_turns, clean_turns)
    pairs = match(mixed, clean, mapping)
    mix_audio = au.read_wav16k(p["audio"])
    mixed_labels = {r["cand_id"]: r["label"] for r in read_json(p["labels"])["labels"]}
    mixed_rows = {(r["utt"], r["window_ms"]): r for r in read_json(p["features"])["rows"]}
    trans = read_json(p["trans"])["candidates"]
    diffs, lab_pairs = {}, []
    for m, c in pairs:
        li = int(c["listener"][2:])
        lis_audio, lis_path = chans[li], src.channels[li] if li < len(src.channels) else None
        # temiz etiket: dinleyici kanalındaki metin + temiz dönüşler
        lis = tr.transcribe(au.segment(lis_audio, c["onset_s"], c["listener_end_s"]), c["onset_s"], lis_path,
                            partial_words=True)
        lab = al.label(c, clean_turns, lis["text"], lis["no_speech_prob"], al.energy_rise_db(mix_audio, c))["label"]
        lab_pairs.append((mixed_labels.get(m["cand_id"]), lab))
        # temiz özellik: dinleyici kanalı (canlı mikrofon karşılığı), aynı bağlam metni
        causal = {"cand_id": c["cand_id"], "onset_s": c["onset_s"], "main": c["main"]}
        ctx_turns = [dict(t, speaker=next((k for k, v in mapping.items() if v == t["speaker"]), t["speaker"]))
                     for t in clean_turns]
        rows = fz.candidate_rows(lis_audio, ch_probs[li], {**causal, "main": m["main"]}, ctx_turns,
                                 trans[str(m["cand_id"])]["context_words"], tiny, lis_path)
        clean_r = next(r for r in rows if r["window_ms"] == 750.0)
        mixed_r = mixed_rows.get((m["cand_id"], 750.0))
        if mixed_r is None:
            continue
        for f in ft.FEATURE_SETS["y5"]:
            a, b = clean_r[f], mixed_r[f]
            a = math.nan if a is None else a
            b = math.nan if b is None else b
            if not (math.isnan(a) and math.isnan(b)):
                diffs.setdefault(f, []).append(abs(a - b) if not (math.isnan(a) or math.isnan(b)) else math.inf)
    return {"source_id": src.source_id, "n_clean": len(clean), "n_mixed": len(mixed), "n_matched": len(pairs),
            "diffs": diffs, "labels": lab_pairs, "mapping": mapping}


def _timing(root: Path, sources: list) -> dict:
    hours, steps = 0.0, {}
    for s in sources:
        p = paths(root, s.source_id)
        hours += read_json(p["prepare"])["duration_s"] / 3600.0
        for k in ("prepare", "diar", "trans", "features"):
            if p[k].exists():
                steps[k] = steps.get(k, 0.0) + float(read_json(p[k]).get("elapsed_s", 0.0))
    return {"audio_hours": hours, "elapsed_s": steps}


def run(root: Path, sources: list, backend: str, label_s: float = 20.0, target_hours: float = TARGET_HOURS) -> dict:
    per = [r for r in (_source_pilot(root, s, backend) for s in sources) if r is not None]
    if not per:
        raise RuntimeError("ayrı kanallı kaynak yok (sources.csv 'channels' sütunu); pilot karşılaştırma yapılamaz")
    n_clean = sum(r["n_clean"] for r in per)
    n_mixed = sum(r["n_mixed"] for r in per)
    n_match = sum(r["n_matched"] for r in per)
    diffs = {}
    for r in per:
        for f, v in r["diffs"].items():
            diffs.setdefault(f, []).extend(v)
    feat = sorted(((f, statistics.median(v), sum(math.isinf(x) for x in v), len(v)) for f, v in diffs.items()),
                  key=lambda x: (-x[2], -x[1]))
    labs = [p for r in per for p in r["labels"] if p[0] is not None]
    agree = sum(a == b for a, b in labs)
    kappa = ev.cohen_kappa([a for a, _ in labs], [b for _, b in labs])
    timing = _timing(root, sources)
    hours = timing["audio_hours"]
    per_hour = {k: v / hours for k, v in timing["elapsed_s"].items()} if hours else {}
    cands_per_hour = n_mixed / hours if hours else 0.0
    res = {
        "backend": backend, "sources": [r["source_id"] for r in per],
        "precision": n_match / n_mixed if n_mixed else None, "recall": n_match / n_clean if n_clean else None,
        "n_clean": n_clean, "n_mixed": n_mixed, "n_matched": n_match,
        "feature_diff_w750": [{"feature": f, "median_abs_diff": None if math.isinf(m) else round(m, 4),
                               "nan_mismatch": k, "n": n} for f, m, k, n in feat],
        "label_agreement": {"n": len(labs), "agree": agree, "kappa": None if kappa is None else round(kappa, 4)},
        "timing": {**timing, "processing_s_per_audio_hour": per_hour},
        "estimate": {
            "target_audio_hours": target_hours,
            "processing_hours": round(sum(per_hour.values()) * target_hours / 3600.0, 2) if per_hour else None,
            "candidates_expected": round(cands_per_hour * target_hours),
            "manual_label_hours": round((TEST_N + KAPPA_N) * label_s / 3600.0, 2),
            "label_s_assumption": label_s,
        },
    }
    out = data_dir(root) / "pilot"
    write_json(out / "pilot.json", res)
    atomic_write_text(out / "pilot.md", markdown(res))
    return res


def _pct(x):
    return "-" if x is None else f"%{100 * x:.0f}"


def markdown(r: dict) -> str:
    e, t = r["estimate"], r["timing"]
    lines = [
        "# Pilot: temiz (ayrı kanal) ve karışık kanal", "",
        f"Arka uç: **{r['backend']}**" + (" (YAPAY SES + sahte arka uç: sayılar yalnızca hattın çalıştığını "
                                          "gösterir, gerçek başarım değildir)" if r["backend"] == "fake" else ""),
        f"Kaynaklar: {', '.join(r['sources'])}", "",
        "## Aday bulma (referans: temiz kanallar)", "",
        f"- kesinlik {_pct(r['precision'])} ({r['n_matched']}/{r['n_mixed']}), duyarlılık {_pct(r['recall'])} "
        f"({r['n_matched']}/{r['n_clean']}); eşleşme: onset ±{MATCH_S} sn ve aynı dinleyici", "",
        "## Özellik farkı (W750, eşleşen adaylar; temiz dinleyici kanalı - karışık ses)", "",
        "| özellik | medyan mutlak fark | yalnız birinde NaN | n |", "|---|---|---|---|"]
    for x in r["feature_diff_w750"][:15]:
        lines.append(f"| {x['feature']} | {'-' if x['median_abs_diff'] is None else x['median_abs_diff']} | "
                     f"{x['nan_mismatch']} | {x['n']} |")
    la = r["label_agreement"]
    lines += ["", "## Otomatik etiket uyumu (aynı kurallar, temiz ve karışık)", "",
              f"- {la['agree']}/{la['n']} uyumlu, Cohen kappa {la['kappa']}", "",
              "## Saat tahmini", "",
              f"- işlenen ses {t['audio_hours'] * 60:.1f} dk; işlem süresi (sn / ses saati): "
              + ", ".join(f"{k} {v:.0f}" for k, v in t["processing_s_per_audio_hour"].items()),
              f"- {e['target_audio_hours']:g} saat ses için tahmini işlem: {e['processing_hours']} saat "
              "(ölçülen; makineye ve arka uca bağlı)",
              f"- beklenen aday: ~{e['candidates_expected']}",
              f"- elle etiketleme ({TEST_N} test + {KAPPA_N} ikinci etiketleyici): {e['manual_label_hours']} saat "
              f"(VARSAYIM: örnek başına {e['label_s_assumption']:g} sn, ölçülmedi)"]
    return "\n".join(lines) + "\n"
