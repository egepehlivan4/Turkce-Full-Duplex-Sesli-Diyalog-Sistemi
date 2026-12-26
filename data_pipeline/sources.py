"""Kaynak listesi (data/sources.csv): kimlik, bağlantı, tür, lisans ve izin durumu.

İNDİRİCİ YOK: yalnızca `local_path`teki yerel dosya işlenir (data/ altına
göreli ya da mutlak). İzin durumu (`permission`) BOŞ ya da ret bildiren
kaynak hiçbir adımda işlenmez; nedeni yazılır.

Sütunlar:
  source_id   harf/rakam/-/_ (klasör adına girer)
  url         yayının herkese açık bağlantısı (paylaşım çıktısına yalnızca bu gider)
  kind        podcast | roportaj | tartisma | sohbet | diger
  license     yayının lisansı / kullanım koşulu (ör. CC-BY-4.0, "standart YouTube lisansı")
  permission  izin durumu: kimin, neye, ne zaman izin verdiği (ör. "yazili_izin 2027-01-10",
              "acik_lisans", "etik_kurul_onayi ..."; yapay deneme: "yapay_veri"). Yalnızca bu
              kelimelerle başlayan değer kabul edilir; boş ya da başka her değer İŞLENMEZ.
  local_path  yerel ses dosyası
  channels    (isteğe bağlı) konuşmacı başına ayrı kanal dosyaları, ";" ile (pilot karşılaştırma)
  notes       serbest not
"""

import re
from dataclasses import dataclass
from pathlib import Path

from data_pipeline.common import data_dir, read_csv

FIELDS = ["source_id", "url", "kind", "license", "permission", "local_path", "channels", "notes"]
KINDS = {"podcast", "roportaj", "tartisma", "sohbet", "diger"}
# YALNIZCA bu kelimelerle başlayan izin durumu kabul edilir; boş, "-", "?", "izin yok", "beklemede"
# ve tanınmayan her değer İŞLENMEZ (izin listesi, ret listesi değil).
ALLOWED = re.compile(r"^\s*(yazili_izin|acik_lisans|etik_kurul_onayi|yapay_veri)\b", re.IGNORECASE)
_ID = re.compile(r"[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class Source:
    source_id: str
    url: str
    kind: str
    license: str
    permission: str
    local_path: Path
    channels: tuple  # ayrı kanal dosyaları (Path) ya da ()
    notes: str = ""


def sources_path(root: Path | None = None) -> Path:
    return data_dir(root) / "sources.csv"


def _resolve(root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else data_dir(root) / p


def load_sources(root: Path | None = None, path: Path | None = None) -> tuple:
    """(işlenecek kaynaklar, atlananlar [(source_id, neden)]). Biçim hatası: ValueError."""
    path = Path(path) if path is not None else sources_path(root)
    if not path.exists():
        raise FileNotFoundError(f"kaynak listesi yok: {path} (şablon: data_pipeline/sources.example.csv)")
    rows = read_csv(path)
    if rows and set(FIELDS) - set(rows[0]):
        raise ValueError(f"{path}: eksik sütun(lar): {sorted(set(FIELDS) - set(rows[0]))}")
    ok, skipped, seen = [], [], set()
    for i, r in enumerate(rows, start=2):
        sid = (r.get("source_id") or "").strip()
        if not _ID.fullmatch(sid):
            raise ValueError(f"{path}:{i}: geçersiz source_id {sid!r} (harf, rakam, - ve _)")
        if sid in seen:
            raise ValueError(f"{path}:{i}: tekrarlanan source_id {sid}")
        seen.add(sid)
        kind = (r.get("kind") or "").strip()
        if kind not in KINDS:
            raise ValueError(f"{path}:{i}: tür {kind!r} geçersiz ({', '.join(sorted(KINDS))})")
        permission = (r.get("permission") or "").strip()
        if not ALLOWED.match(permission):
            why = "boş" if not permission else f"{permission!r} tanınmıyor (yazili_izin | acik_lisans | etik_kurul_onayi)"
            skipped.append((sid, f"izin durumu {why}: işlenmez"))
            continue
        if not (r.get("url") or "").strip():
            raise ValueError(f"{path}:{i}: {sid} için bağlantı (url) boş")
        local = (r.get("local_path") or "").strip()
        if not local:
            skipped.append((sid, "local_path boş (indirici yok; dosyayı elle data/ altına koyun)"))
            continue
        local_path = _resolve(root, local)
        if not local_path.exists():
            skipped.append((sid, f"yerel dosya yok: {local_path}"))
            continue
        channels = tuple(_resolve(root, c.strip()) for c in (r.get("channels") or "").split(";") if c.strip())
        ok.append(Source(sid, r["url"].strip(), kind, (r.get("license") or "").strip(), permission, local_path,
                         channels, (r.get("notes") or "").strip()))
    return ok, skipped


def report_skipped(skipped: list) -> None:
    for sid, why in skipped:
        print(f"ATLANDI {sid}: {why}")
