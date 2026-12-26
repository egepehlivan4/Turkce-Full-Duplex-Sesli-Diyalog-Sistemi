"""Kaynakların özellik satırları + etiketler -> data/datasets/<ad>/ (train_classifier biçimi).

  dataset.csv, build.json : train_classifier --from-dataset ile eğitilir (ayrı süreç, torch'suz)
  audit.json, audit.md    : kestirme denetimi (doğal veride de ZORUNLU; CLAUDE.md)

Etiket kaynağı: "auto" (otomatik etiket; unclear dışarıda, şüpheli düşük ağırlık) ya
da bir etiketleyici adı (data/labels/<kaynak>_<ad>.csv, label_session biçimi; büyük
harfle işaretlenen şüpheli). Doğal veride konum özellikleri (ctx_spoken_words,
ctx_ms_since_sentence_start) varsayılan AÇIK; denetim sonucu rapora yazılır.
"""

import math
import sys
from collections import Counter
from pathlib import Path

from data_pipeline.common import data_dir, read_csv, read_json, write_json, atomic_write_text
from data_pipeline.steps import paths
from modules import features as ft

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import train_classifier as tc  # noqa: E402  (torch'suz; eğitim ayrı süreçte)

CLASSES = tc.CLASSES


ONSET_TOL_MS = 1.0


def labels_dir(root: Path) -> Path:
    return data_dir(root) / "labels"


def load_labels(root: Path, sid: str, labeler: str) -> dict:
    """{utt: (label, suspicious)}."""
    if labeler == "auto":
        p = paths(root, sid)["labels"]
        if not p.exists():
            raise RuntimeError(f"{sid}: önce 'autolabel'")
        return {r["cand_id"]: (r["label"], bool(r["suspicious"])) for r in read_json(p)["labels"]}
    p = labels_dir(root) / f"{sid}_{labeler}.csv"
    if not p.exists():
        return {}
    rows = read_csv(p)
    onsets = {c["cand_id"]: c["onset_s"] * 1000.0 for c in read_json(paths(root, sid)["cands"])["candidates"]}
    for r in rows:  # cand_id sıra numarasıdır: adaylar yeniden üretildiyse etiket başka olaya düşer
        u = int(r["utt"])
        if u not in onsets or abs(float(r["onset_ms"]) - onsets[u]) > ONSET_TOL_MS:
            raise RuntimeError(f"{p}: etiket {u} (onset {r['onset_ms']} ms) güncel adaylarla eşleşmiyor: "
                               f"etiketler eski adaylara ait (adaylar yeniden üretilmiş); yeniden etiketleyin")
    return {int(r["utt"]): (r["label"], str(r.get("suspicious") or "").strip() in ("1", "True", "true"))
            for r in rows}


def collect(root: Path, sources: list, labeler: str = "auto", suspicious_weight: float = tc.SUSPICIOUS_WEIGHT,
            only: dict | None = None) -> tuple:
    """(örnekler, atlananlar). only: {kaynak: {utt, ...} ya da None (tamamı)} verilirse yalnızca onlar."""
    samples, skipped = [], Counter()
    for s in sources:
        if only is not None and s.source_id not in only:
            continue
        fpath = paths(root, s.source_id)["features"]
        if not fpath.exists():
            raise RuntimeError(f"{s.source_id}: önce 'features'")
        labels = load_labels(root, s.source_id, labeler)
        for r in read_json(fpath)["rows"]:
            utt = int(r["utt"])
            if only is not None and only[s.source_id] is not None and utt not in only[s.source_id]:
                continue
            lab = labels.get(utt)
            if lab is None:
                skipped["unlabeled"] += 1
                continue
            label, susp = lab
            if label not in CLASSES:
                skipped[f"label_{label}"] += 1
                continue
            row = {k: (math.nan if v is None else v) for k, v in r.items()}
            samples.append({**row, "session": s.source_id, "utt": utt, "label": label, "cue_type": "",
                            "weight": suspicious_weight if susp else 1.0})
    return samples, skipped


def audit_markdown(name: str, labeler: str, audit: dict, warnings: list, excluded: list, summary: dict,
                   kinds: dict | None = None) -> str:
    lines = [f"# Kestirme denetimi: {name}", "",
             f"Etiket kaynağı: **{labeler}**" + (" (otomatik, zayıf denetim: denetim de bu etiketlere göre)"
                                                if labeler == "auto" else ""),
             f"Örnek: {summary}", "",
             "Her bağlam özelliği TEK BAŞINA geri bildirim / söz kesmeyi ne kadar ayırıyor (ROC-AUC, söz kesme "
             f"pozitif). |AUC-0,5| > {tc.SHORTCUT_GAP} = olası kestirme.", "",
             "Konum özellikleri (ctx_spoken_words, ctx_ms_since_sentence_start): "
             + ("modelden ÇIKARILDI (--exclude-features)." if excluded else
                "doğal veride AÇIK; kestirme sayılırsa sonuç yorumlanmadan önce veri incelenmeli."), "",
             "| W | özellik | AUC | n (söz kesme / geri bildirim) | modelde | durum |", "|---|---|---|---|---|---|"]
    for w, feats in sorted(audit.items()):
        for f, v in feats.items():
            auc = v["auc"]
            flag = "-" if auc is None else ("OLASI KESTİRME" if abs(auc - 0.5) > tc.SHORTCUT_GAP else "ok")
            lines.append(f"| {w:g} | {f} | {'-' if auc is None else f'{auc:.2f}'} | {v['n_int']} / {v['n_bc']} | "
                         f"{'evet' if v['in_model'] else 'hayır'} | {flag} |")
    if kinds:
        lines += ["", "## Aday türü x etiket (seçim etkisi)", "",
                  "Duraksama adayı yalnızca ana konuşmacı PAUSE_MAX_S içinde sürdürünce oluşur (geleceğe bakan "
                  "seçim): duraksama adayları neredeyse hep geri bildirimdir; tür ve onu ele veren özellikler "
                  "(pre_audio sessizliği, ctx_*) etiketin vekili olabilir. Tür başına sayım:", "",
                  "| tür | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
        for k in sorted(kinds):
            lines.append(f"| {k} | " + " | ".join(str(kinds[k].get(c, 0)) for c in CLASSES) + " |")
    lines += ["", "## Uyarılar", ""] + ([f"- {w}" for w in warnings] or ["- yok"])
    return "\n".join(lines) + "\n"


def build(root: Path, sources: list, name: str, labeler: str = "auto", exclude: tuple = (),
          only: dict | None = None, note: str = "") -> dict:
    out = data_dir(root) / "datasets" / name
    samples, skipped = collect(root, sources, labeler, only=only)
    if not samples:
        raise RuntimeError("etiketli örnek yok")
    excluded = [n for g in exclude for n in ft.DROP_GROUPS[g]]
    out.mkdir(parents=True, exist_ok=True)
    tc.write_rows(out / "dataset.csv", samples, tc.DATASET_META + list(ft.FEATURE_SETS["y5"]))
    settings = {"source": "data_pipeline", "labeler": labeler, "exclude_features": list(exclude), "natural": True,
                "note": note}
    write_json(out / "build.json", {"skipped": dict(skipped), "settings": settings})
    audit, warnings = tc.shortcut_audit(samples, excluded=excluded)
    if labeler == "auto":  # örtüşmede metin karışık: "other" olup olmadığı denetlenemeyen etiketler
        unchecked = sum(bool(x.get("other_unchecked")) for s in sources
                        if paths(root, s.source_id)["labels"].exists()
                        for x in read_json(paths(root, s.source_id)["labels"])["labels"])
        if unchecked:
            warnings = list(warnings) + [f"{unchecked} otomatik etikette 'other' denetlenemedi (örtüşmede metin ana "
                                         f"konuşmacıyla karışık; gülme/öksürük geri bildirim sayılmış olabilir)"]
    summary = dict(Counter(s["label"] for s in samples if s["window_ms"] == max(x["window_ms"] for x in samples)))
    write_json(out / "audit.json", {"audit": {str(k): v for k, v in audit.items()}, "warnings": warnings,
                                    "excluded_features": excluded})
    kinds = {}
    for s in sources:
        if only is not None and s.source_id not in only:
            continue
        kind_of = {c["cand_id"]: c["kind"] for c in read_json(paths(root, s.source_id)["cands"])["candidates"]}
        for utt, (lab, _) in load_labels(root, s.source_id, labeler).items():
            if lab in CLASSES and utt in kind_of and (only is None or only[s.source_id] is None or utt in only[s.source_id]):
                kinds.setdefault(kind_of[utt], {})[lab] = kinds.setdefault(kind_of[utt], {}).get(lab, 0) + 1
    atomic_write_text(out / "audit.md", audit_markdown(name, labeler, audit, warnings, excluded, summary, kinds))
    return {"dir": out, "n": len(samples), "summary": summary, "warnings": warnings, "skipped": dict(skipped)}
