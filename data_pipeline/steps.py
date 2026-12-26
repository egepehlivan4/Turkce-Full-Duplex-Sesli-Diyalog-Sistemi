"""Hattın adımları (kaynak başına; her biri ayrı komut, yarıda kalırsa devam).

prepare -> diarize -> candidates -> transcribe -> autolabel -> features

Çıktılar data/work/<kaynak>/ altında; her JSON'da "input" parmak izi var
(common.is_done): girdi değişmediyse adım atlanır.
"""

import time
from pathlib import Path

from data_pipeline import audio as au
from data_pipeline import backends
from data_pipeline.candidates import find_candidates
from data_pipeline.common import code_hash, fingerprint, is_done, read_json, work_dir, write_json

CONTEXT_S = 8.0  # bağlam metni için onset'ten ÖNCEKİ en fazla bu kadar ses yazıya dökülür


def paths(root: Path, sid: str) -> dict:
    w = work_dir(root, sid)
    return {"dir": w, "audio": w / "audio.wav", "prepare": w / "prepare.json", "diar": w / "diarization.json",
            "cands": w / "candidates.json", "trans": w / "transcript.json", "labels": w / "labels_auto.json",
            "vad": w / "vad.json", "features": w / "features.json"}


def _need(path: Path, step: str) -> None:
    if not Path(path).exists():
        raise RuntimeError(f"{path.parent.name}: önce '{step}' adımını çalıştırın ({path.name} yok)")


def prepare(root: Path, src, force: bool = False) -> str:
    """Yerel dosya -> 16 kHz mono audio.wav (+ ayrı kanallar channel_<i>.wav)."""
    p = paths(root, src.source_id)
    inputs = [src.local_path, *src.channels]
    fp = fingerprint(inputs, {"sr": au.SR})
    if not force and is_done(p["prepare"], fp):
        return "atlandı (hazır)"
    t0 = time.perf_counter()
    audio = au.load_mono16k(src.local_path)
    au.write_wav(p["audio"], audio)
    channels = []
    for i, ch in enumerate(src.channels):
        out = p["dir"] / f"channel_{i}.wav"
        au.write_wav(out, au.load_mono16k(ch))
        channels.append(out.name)
    write_json(p["prepare"], {"input": fp, "duration_s": len(audio) / au.SR, "channels": channels,
                              "elapsed_s": time.perf_counter() - t0})
    return f"{len(audio) / au.SR:.1f} sn"


def diarize(root: Path, src, backend: str, force: bool = False, diarizer=None) -> str:
    p = paths(root, src.source_id)
    _need(p["prepare"], "prepare")
    diarizer = diarizer or backends.make("diarizer", backend)
    fp = fingerprint([p["audio"]], {"backend": diarizer.name, "model": getattr(diarizer, "model", "")})
    if not force and is_done(p["diar"], fp):
        return "atlandı (hazır)"
    t0 = time.perf_counter()
    turns = diarizer.diarize(p["audio"], src.local_path)
    write_json(p["diar"], {"input": fp, "backend": diarizer.name, "exclusive": False, "turns": turns,
                           "elapsed_s": time.perf_counter() - t0})
    return f"{len(turns)} dönüş, {len({t['speaker'] for t in turns})} konuşmacı"


def candidates(root: Path, src, force: bool = False) -> str:
    p = paths(root, src.source_id)
    _need(p["diar"], "diarize")
    from data_pipeline import candidates as cmod

    fp = fingerprint([p["diar"]], {"code": code_hash(cmod.__file__),
                                   **{k: getattr(cmod, k) for k in ("MERGE_GAP_S", "MIN_MAIN_S", "PAUSE_MAX_S", "MIN_LISTENER_S")}})
    if not force and is_done(p["cands"], fp):
        return "atlandı (hazır)"
    cands = find_candidates(read_json(p["diar"])["turns"])
    write_json(p["cands"], {"input": fp, "candidates": cands})
    kinds = {k: sum(c["kind"] == k for c in cands) for k in ("overlap", "pause")}
    return f"{len(cands)} aday ({kinds['overlap']} örtüşme, {kinds['pause']} duraksama)"


def transcribe(root: Path, src, backend: str, force: bool = False, transcriber=None) -> str:
    """Tüm kaydın kelime zaman damgalı metni + aday başına:
    listener: dinleyici dönüşünün [onset, dönüş sonu] metni (yalnızca etikette; geleceği görür).
      text = karışık sesin tüm metni; listener_text = orta noktası ana konuşmacının HİÇBİR
      dönüşüne düşmeyen kelimeler (örtüşmede ana konuşmacının sözleri dinleyiciye yazılmaz);
      n_mixed = ana konuşmacının dönüşüne düşen (kime ait olduğu ayrılamayan) kelime sayısı.
    context_words: [onset-CONTEXT_S, onset] sesinin metni (özelliklerde; onset'ten sonrasını GÖRMEZ)."""
    p = paths(root, src.source_id)
    _need(p["cands"], "candidates")
    tr = transcriber or backends.make("transcriber", backend)
    from config import SETTINGS

    fp = fingerprint([p["audio"], p["cands"], p["diar"]],
                     {"backend": tr.name, "model": getattr(tr, "model_size", ""), "context_s": CONTEXT_S,
                      "language": SETTINGS.asr_language, "code": code_hash(__file__)})
    if not force and is_done(p["trans"], fp):
        return "atlandı (hazır)"
    t0 = time.perf_counter()
    audio = au.read_wav16k(p["audio"])
    full = tr.transcribe(audio, 0.0, src.local_path)
    turns = read_json(p["diar"])["turns"]
    per = {}
    for c in read_json(p["cands"])["candidates"]:
        t = c["onset_s"]
        lis = tr.transcribe(au.segment(audio, t, c["listener_end_s"]), t, src.local_path, partial_words=True)
        mains = [x for x in turns if x["speaker"] == c["main"]]
        own, mixed = [], 0
        for w in lis["words"]:
            mid = (w["start"] + w["end"]) / 2
            if any(x["start"] <= mid <= x["end"] for x in mains):
                mixed += 1
            else:
                own.append(w["word"])
        c0 = max(0.0, t - CONTEXT_S)
        ctx = tr.transcribe(au.segment(audio, c0, t), c0, src.local_path)
        per[str(c["cand_id"])] = {"listener": {"text": lis["text"], "listener_text": " ".join(own).strip(),
                                               "n_mixed": mixed, "no_speech_prob": lis["no_speech_prob"]},
                                  "context_words": [w for w in ctx["words"] if w["end"] <= t + 1e-6]}
    write_json(p["trans"], {"input": fp, "backend": tr.name, "words": full["words"], "candidates": per,
                            "elapsed_s": time.perf_counter() - t0})
    return f"{len(full['words'])} kelime, {len(per)} aday"


def autolabel(root: Path, src, force: bool = False) -> str:
    from data_pipeline import autolabel as al

    p = paths(root, src.source_id)
    _need(p["trans"], "transcribe")
    fp = fingerprint([p["cands"], p["trans"], p["diar"], p["audio"]],
                     {"rules": [al.OTHER_NSP, al.HOLD_S, al.CONTINUE_S, al.LONG_OVERLAP_S, al.ENERGY_RISE_DB, al.REF_S],
                      "code": code_hash(al.__file__, al.__file__.replace("autolabel.py", "candidates.py"))})
    if not force and is_done(p["labels"], fp):
        return "atlandı (hazır)"
    audio = au.read_wav16k(p["audio"])
    turns = read_json(p["diar"])["turns"]
    per = read_json(p["trans"])["candidates"]
    out = []
    for c in read_json(p["cands"])["candidates"]:
        lis = per[str(c["cand_id"])]["listener"]
        rise = al.energy_rise_db(audio, c)
        r = al.label(c, turns, lis.get("listener_text", lis["text"]), lis["no_speech_prob"], rise,
                     n_mixed=lis.get("n_mixed", 0))
        out.append({"other_unchecked": False, **r, "kind": c["kind"], "onset_s": c["onset_s"], "overlap_s": c["overlap_s"],
                    "energy_rise_db": None if rise != rise else round(rise, 2)})
    write_json(p["labels"], {"input": fp, "labels": out})
    counts = {}
    for r in out:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    n_susp = sum(r["suspicious"] for r in out)
    return f"{dict(sorted(counts.items()))}, şüpheli {n_susp}"


def features(root: Path, src, backend: str, force: bool = False, tiny=None, vad=None) -> str:
    from data_pipeline import featurize as fz

    p = paths(root, src.source_id)
    _need(p["trans"], "transcribe")
    vad = vad or backends.make("vad", backend)
    fp_vad = fingerprint([p["audio"]], {"vad": vad.name})
    audio = au.read_wav16k(p["audio"])
    if force or not is_done(p["vad"], fp_vad):
        write_json(p["vad"], {"input": fp_vad, "probs": vad.probs(audio)})
    from config import SETTINGS
    from modules import features as ft

    from modules import context as ctxmod, decision as decmod

    settings = {"tiny": getattr(tiny, "name", backend), "windows": list(SETTINGS.decision_windows_ms),
                "asr_at": list(SETTINGS.decision_asr_at_ms), "feature_version": ft.FEATURE_VERSION,
                "features_src": ft.feature_signature(),
                # kesim anı, tiny ve VAD ayarları ile karar/bağlam/özellik-hazırlama kodu: değişince yeniden
                "lead_ms": SETTINGS.barge_in_decision_lead_ms, "preroll_ms": SETTINGS.decision_asr_preroll_ms,
                "vad": [SETTINGS.vad_threshold, SETTINGS.vad_min_speech_ms], "tiny_model": SETTINGS.asr_partial_model,
                "tiny_max_tokens": SETTINGS.asr_partial_max_new_tokens, "language": SETTINGS.asr_language,
                "fz": [fz.TINY_LATENCY_MS, fz.LEAD_IN_S, fz.TURN_GAP_S],
                "code": code_hash(fz.__file__, decmod.__file__, ctxmod.__file__)}
    fp = fingerprint([p["cands"], p["trans"], p["diar"], p["vad"]], settings)
    if not force and is_done(p["features"], fp):
        return "atlandı (hazır)"
    t0 = time.perf_counter()
    tiny = tiny or backends.make("tiny", backend)
    probs = [tuple(x) for x in read_json(p["vad"])["probs"]]
    turns = read_json(p["diar"])["turns"]
    per = read_json(p["trans"])["candidates"]
    rows = []
    for c in read_json(p["cands"])["candidates"]:
        # Yalnızca onset, ana konuşmacı ve kimlik geçer: adayın geleceğe ait alanları özelliğe giremez.
        causal = {"cand_id": c["cand_id"], "onset_s": c["onset_s"], "main": c["main"]}
        rows += fz.candidate_rows(audio, probs, causal, turns, per[str(c["cand_id"])]["context_words"],
                                  tiny, src.local_path)
    write_json(p["features"], {"input": fp, "rows": [fz.to_json_row(r) for r in rows],
                               "elapsed_s": time.perf_counter() - t0})
    return f"{len(rows)} satır"
