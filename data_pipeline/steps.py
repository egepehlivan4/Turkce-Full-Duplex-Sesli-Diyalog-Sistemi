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
from data_pipeline.common import fingerprint, is_done, read_json, work_dir, write_json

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
    fp = fingerprint([p["diar"]], {})
    if not force and is_done(p["cands"], fp):
        return "atlandı (hazır)"
    cands = find_candidates(read_json(p["diar"])["turns"])
    write_json(p["cands"], {"input": fp, "candidates": cands})
    kinds = {k: sum(c["kind"] == k for c in cands) for k in ("overlap", "pause")}
    return f"{len(cands)} aday ({kinds['overlap']} örtüşme, {kinds['pause']} duraksama)"


def transcribe(root: Path, src, backend: str, force: bool = False, transcriber=None) -> str:
    """Tüm kaydın kelime zaman damgalı metni + aday başına:
    listener: dinleyici dönüşünün [onset, dönüş sonu] metni (yalnızca etikette; geleceği görür),
    context_words: [onset-CONTEXT_S, onset] sesinin metni (özelliklerde; onset'ten sonrasını GÖRMEZ)."""
    p = paths(root, src.source_id)
    _need(p["cands"], "candidates")
    tr = transcriber or backends.make("transcriber", backend)
    fp = fingerprint([p["audio"], p["cands"]], {"backend": tr.name, "model": getattr(tr, "model_size", ""),
                                                "context_s": CONTEXT_S})
    if not force and is_done(p["trans"], fp):
        return "atlandı (hazır)"
    t0 = time.perf_counter()
    audio = au.read_wav16k(p["audio"])
    full = tr.transcribe(audio, 0.0, src.local_path)
    per = {}
    for c in read_json(p["cands"])["candidates"]:
        t = c["onset_s"]
        lis = tr.transcribe(au.segment(audio, t, c["listener_end_s"]), t, src.local_path, partial_words=True)
        c0 = max(0.0, t - CONTEXT_S)
        ctx = tr.transcribe(au.segment(audio, c0, t), c0, src.local_path)
        per[str(c["cand_id"])] = {"listener": {"text": lis["text"], "no_speech_prob": lis["no_speech_prob"]},
                                  "context_words": [w for w in ctx["words"] if w["end"] <= t + 1e-6]}
    write_json(p["trans"], {"input": fp, "backend": tr.name, "words": full["words"], "candidates": per,
                            "elapsed_s": time.perf_counter() - t0})
    return f"{len(full['words'])} kelime, {len(per)} aday"


def autolabel(root: Path, src, force: bool = False) -> str:
    from data_pipeline import autolabel as al

    p = paths(root, src.source_id)
    _need(p["trans"], "transcribe")
    fp = fingerprint([p["cands"], p["trans"], p["diar"], p["audio"]],
                     {"rules": [al.OTHER_NSP, al.HOLD_S, al.CONTINUE_S, al.LONG_OVERLAP_S, al.ENERGY_RISE_DB]})
    if not force and is_done(p["labels"], fp):
        return "atlandı (hazır)"
    audio = au.read_wav16k(p["audio"])
    turns = read_json(p["diar"])["turns"]
    per = read_json(p["trans"])["candidates"]
    out = []
    for c in read_json(p["cands"])["candidates"]:
        lis = per[str(c["cand_id"])]["listener"]
        rise = al.energy_rise_db(audio, c)
        r = al.label(c, turns, lis["text"], lis["no_speech_prob"], rise)
        out.append({**r, "kind": c["kind"], "onset_s": c["onset_s"], "overlap_s": c["overlap_s"],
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

    settings = {"tiny": getattr(tiny, "name", backend), "windows": list(SETTINGS.decision_windows_ms),
                "asr_at": list(SETTINGS.decision_asr_at_ms), "feature_version": ft.FEATURE_VERSION,
                "features_src": ft.feature_signature()}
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
