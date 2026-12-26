"""Veri hattının ortak parçaları: yollar, atomik yazma, adım devamı.

Her adım kaynak başına bir çıktı dosyası yazar (geçici dosya + replace: yarıda
kesilirse eski/eksik dosya kalmaz). Çıktının içinde "input" parmak izi (girdi
dosyalarının boyutu/zamanı + adım ayarları) saklanır; aynı komut tekrar
çalışınca parmak izi tutan kaynak atlanır (devam), tutmayan yeniden işlenir.
"""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SETTINGS  # noqa: E402

SR = 16000  # hattın tek örnekleme hızı (canlı sistemle aynı)


def data_dir(root: Path | None = None) -> Path:
    return Path(root) if root is not None else Path(SETTINGS.data_dir)


def work_dir(root: Path, source_id: str) -> Path:
    return data_dir(root) / "work" / source_id


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path: Path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=1))


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list, fields: list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def read_csv(path: Path) -> list:
    with open(path, encoding="utf-8-sig", newline="") as f:  # Excel (Windows) BOM'u
        return list(csv.DictReader(f))


def file_stamp(path: Path) -> dict:
    st = Path(path).stat()
    return {"name": Path(path).name, "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def fingerprint(inputs: list, settings: dict) -> str:
    """Girdi dosyaları + ayarlar -> kısa özet (devam kararı için)."""
    blob = json.dumps({"inputs": [file_stamp(p) for p in inputs], "settings": settings}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def code_hash(*files) -> str:
    """Kaynak kod özeti: kural/özellik kodu değişince eski çıktı 'hazır' sayılmasın."""
    h = hashlib.sha256()
    for f in files:
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:16]


def is_done(out_path: Path, fp: str) -> bool:
    """Çıktı var ve aynı girdilerle üretilmiş mi (JSON çıktılarda "input" alanı)."""
    out_path = Path(out_path)
    if not out_path.exists():
        return False
    try:
        return read_json(out_path).get("input") == fp
    except (ValueError, OSError):
        return False  # yarım/bozuk çıktı: yeniden üret
