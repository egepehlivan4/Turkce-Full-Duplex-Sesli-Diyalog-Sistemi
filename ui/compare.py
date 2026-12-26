"""Karşılaştırma ekranının verisi: tools/compare_methods.py çıktıları
(results/compare/<ad>_samples.csv + <ad>.csv + <ad>.md) ve tools/evaluate.py
çıktısı (results/eval/evaluation.csv). Yalnızca okur; hiçbir şey yeniden
hesaplanmaz (oranlar ve Wilson aralıkları araçların yazdığı gibi)."""

import csv
import math
import re
from pathlib import Path

from config import SETTINGS
from ui.server import ApiError

COMPARE_DIR = SETTINGS.base_dir / "results" / "compare"
EVAL_FILE = SETTINGS.base_dir / "results" / "eval" / "evaluation.csv"
NAME_RE = re.compile(r"^[0-9A-Za-z_\-]{1,80}$")
DATA_WARNING = "Tek konuşmacı, yönergeli veri: yalnızca hat denemesi. Az örnek; geniş güven aralıkları. Model demo amaçlıdır, başarı ölçüsü değildir."
# Arayüzde gösterilen yöntemler ve sırası (karşılaştırmadaki 'enerjisiz' varyantları ayrı).
METHOD_ORDER = ("Y1", "Y2 öğrenilen", "Y2 sabit", "Y3", "Y5", "Y4")
METRICS = ("false_stop", "catch", "other_stop", "q_false_stop")


def _num(value):
    if value in (None, ""):
        return None
    try:
        x = float(value)
    except ValueError:
        return None
    return None if math.isnan(x) else x


def _read(path: Path) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _info(md: Path) -> list:
    """Özet .md'nin tablo öncesi satırları (başlık, not, model/test, uyarılar)."""
    if not md.is_file():
        return []
    lines = []
    for line in md.read_text(encoding="utf-8").splitlines():
        if line.startswith("|"):
            break
        text = line.lstrip("#").strip().strip("*").strip()
        text = re.sub(r"[\[\]{}']", "", text)  # Python liste/sözlük yazımı: ['a', 'b'] -> a, b
        if text:
            lines.append(text)
    return lines


def _ratio(row: dict, key: str):
    n = _num(row.get(f"{key}_n"))
    if not n:
        return None
    return {"x": int(_num(row.get(f"{key}_x")) or 0), "n": int(n),
            "lo": _num(row.get(f"{key}_lo", row.get(f"{key}_ci_low"))),
            "hi": _num(row.get(f"{key}_hi", row.get(f"{key}_ci_high")))}


def _thresholds(value):
    """'[416.0]' / '[416.0, 432.0]' (katlara göre) -> '416' / '416, 432'."""
    nums = [_num(x) for x in re.findall(r"[-0-9.]+", value or "")]
    return ", ".join(f"{x:.0f}" for x in nums if x is not None) or None


def list_comparisons(compare_dir: Path = COMPARE_DIR) -> list:
    out = []
    for samples in sorted(Path(compare_dir).glob("*_samples.csv")):
        name = samples.name[: -len("_samples.csv")]
        if NAME_RE.match(name) and samples.with_name(f"{name}.csv").is_file():
            out.append({"id": name, "bilgi": _info(samples.with_name(f"{name}.md"))})
    return out


def comparison(name: str, compare_dir: Path = COMPARE_DIR) -> dict:
    if not NAME_RE.match(name or ""):
        raise ApiError(400, "geçersiz karşılaştırma adı")
    samples_path = Path(compare_dir) / f"{name}_samples.csv"
    metrics_path = Path(compare_dir) / f"{name}.csv"
    if not samples_path.is_file() or not metrics_path.is_file():
        raise ApiError(404, f"karşılaştırma yok: {name}")
    rows = _read(samples_path)
    present = [m for m in METHOD_ORDER if rows and m in rows[0]]
    samples = {}
    for r in rows:
        key = (r["session"], r["utt"])
        s = samples.setdefault(key, {"oturum": r["session"], "utt": int(float(r["utt"])), "etiket": r["label"],
                                     "pencereler": {}})
        w = int(float(r["window_ms"]))
        s["pencereler"][w] = {
            "metin": r.get("asr_text") or None,
            "kararlar": {m: (r.get(m) or None) for m in present},
            "olasilik": {m: {"p": _num(r.get(f"{m}_p")), "esik": _num(r.get(f"{m}_thr"))}
                         for m in ("Y3", "Y5") if f"{m}_p" in r},
        }
    metrics = []
    for r in _read(metrics_path):
        if r.get("variant") or r.get("subset") or r["method"] not in present:
            continue  # 'enerjisiz' / 'soruyu cevapla hariç' varyantları özet .md'de
        metrics.append({"yontem": r["method"], "pencere": int(float(r["window_ms"])), "n": int(float(r["n"])),
                        **{k: _ratio(r, k) for k in METRICS},
                        "auc": _num(r.get("auc")), "gecikme_medyan": _num(r.get("latency_median_ms")),
                        "esik_y2": _thresholds(r.get("y2_thresholds_ms"))})
    metrics.sort(key=lambda m: (m["pencere"], METHOD_ORDER.index(m["yontem"])))
    return {"id": name, "bilgi": _info(Path(compare_dir) / f"{name}.md"), "uyari": DATA_WARNING,
            "yontemler": present, "ornekler": sorted(samples.values(), key=lambda s: (s["oturum"], s["utt"])),
            "olcumler": metrics}


def evaluation(path: Path = EVAL_FILE) -> dict:
    """tools/evaluate.py sonuçları (çevrimdışı tekrar, Y1/Y2)."""
    if not Path(path).is_file():
        return {"satirlar": [], "uyari": DATA_WARNING}
    out = []
    for r in _read(path):
        out.append({"strateji": r["strategy"], "pencere": int(float(r["applied_window_ms"])), "alt_kume": r["subset"],
                    "n": int(float(r["n_labeled"])), "kesilmis": int(float(r.get("n_truncated") or 0)),
                    **{k: _ratio(r, k) for k in ("false_stop", "catch", "other_stop")},
                    "gecikme_medyan": _num(r.get("latency_median_ms")), "esik_ms": _num(r.get("min_duration_ms"))})
    return {"satirlar": out, "uyari": DATA_WARNING}
