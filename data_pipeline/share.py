"""Paylaşım çıktısı: YALNIZCA bağlantı, zaman damgası ve etiket (önerideki telif/etik koşulu:
ses ve metin yeniden dağıtılmaz).

  url, start_s, end_s, label
start_s = dinleyici sesinin başlangıcı (onset), end_s = dinleyici dönüşünün sonu; kaynağın
kendi zaman çizelgesinde (yayın başı = 0). Belirsiz (unclear) örnekler yazılmaz.
validate(): sütunlar tam bu dört, url kaynak listesinde, sayı alanları sayı, etiket sınıf adı,
dosya metin (ses baytı yok) ve kaynakların yazıya dökülmüş metninden ardışık iki kelime
bile içermiyor. Dışa aktarma doğrulamadan geçmezse dosya silinir ve hata verilir.
"""

import csv
import math
import re
from pathlib import Path

from data_pipeline.common import data_dir, read_json, write_csv
from data_pipeline.dataset import load_labels
from data_pipeline.steps import paths

FIELDS = ["url", "start_s", "end_s", "label"]  # yazıcı
ALLOWED = ("url", "start_s", "end_s", "label")  # doğrulayıcı (yazıcıdan bağımsız: yazıcı bozulsa da yakalar)
CLASSES = ("backchannel", "interruption", "other")
_WORD = re.compile(r"[^\W\d_]{2,}", re.UNICODE)


class ShareLeak(Exception):
    pass


def _bigrams(text: str) -> set:
    w = [x.lower() for x in _WORD.findall(text)]
    return {f"{a} {b}" for a, b in zip(w, w[1:])}


def transcript_bigrams(root: Path, sources: list) -> set:
    out = set()
    for s in sources:
        p = paths(root, s.source_id)["trans"]
        if p.exists():
            tr = read_json(p)
            out |= _bigrams(" ".join(w["word"] for w in tr["words"]))
            for c in tr["candidates"].values():
                out |= _bigrams(c["listener"]["text"])
    return out


def validate(path: Path, urls: set, forbidden_bigrams: set) -> int:
    raw = Path(path).read_bytes()
    if raw[:4] in (b"RIFF", b"fLaC", b"OggS", b"ID3\x03") or b"\x00" in raw:
        raise ShareLeak("dosyada ses/ikili veri var")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ShareLeak(f"metin değil: {exc}") from None
    rows = list(csv.reader(text.splitlines()))
    if not rows or tuple(rows[0]) != ALLOWED:
        raise ShareLeak(f"sütunlar yalnızca {list(ALLOWED)} olmalı: {rows[0] if rows else []}")
    for i, r in enumerate(rows[1:], start=2):
        if len(r) != len(ALLOWED):
            raise ShareLeak(f"satır {i}: {len(r)} alan")
        url, a, b, lab = r
        if url not in urls:
            raise ShareLeak(f"satır {i}: kaynak listesinde olmayan bağlantı")
        try:
            fa, fb = float(a), float(b)
        except ValueError:
            raise ShareLeak(f"satır {i}: zaman damgası sayı değil") from None
        if not (math.isfinite(fa) and math.isfinite(fb) and 0 <= fa <= fb):
            raise ShareLeak(f"satır {i}: geçersiz zaman aralığı")
        if lab not in CLASSES:
            raise ShareLeak(f"satır {i}: etiket {lab!r} sınıf adı değil")
    # url sütunu kaynak listesindeki değerle birebir aynı olmalı (yukarıda); bölüm adı konuşulan
    # sözleri içerebileceği için metin denetimi url DIŞINDAKİ alanlarda yapılır.
    leak = _bigrams("\n".join(",".join(r[1:]) for r in rows[1:])) & forbidden_bigrams
    if leak:
        raise ShareLeak(f"yazıya dökülmüş metin sızmış: {sorted(leak)[:3]}")
    return len(rows) - 1


def export(root: Path, sources: list, name: str, labeler: str) -> dict:
    rows = []
    for s in sources:
        cands = {c["cand_id"]: c for c in read_json(paths(root, s.source_id)["cands"])["candidates"]}
        for utt, (label, _) in sorted(load_labels(root, s.source_id, labeler).items()):
            if label in CLASSES and utt in cands:
                c = cands[utt]
                rows.append({"url": s.url, "start_s": f"{c['onset_s']:.3f}", "end_s": f"{c['listener_end_s']:.3f}",
                             "label": label})
    out = data_dir(root) / "share" / f"{name}.csv"
    write_csv(out, rows, FIELDS)
    try:
        n = validate(out, {s.url for s in sources}, transcript_bigrams(root, sources))
    except Exception:
        out.unlink(missing_ok=True)  # doğrulanmamış paylaşım dosyası kalmaz
        raise
    return {"path": out, "n": n}
