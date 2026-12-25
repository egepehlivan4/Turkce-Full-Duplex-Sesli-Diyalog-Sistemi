"""
Tek komutla: tüm geçerli yönergeli oturumları bul -> Y3/Y5 modelini eğit
(enerjili + enerjisiz) -> yöntemleri karşılaştır -> tek sayfalık özet yaz.

  1. results/labels/<oturum>_yonerge.csv olan ve results/sessions/ altında
     .jsonl + .wav'ı bulunan oturumlar. Eksik dosyalı ya da etiketsiz olanlar
     adıyla yazılır. 10'dan az geçerli örnekli oturumları train_classifier
     dışarıda bırakır (adı ve sayısı özete girer).
  2. tools/train_classifier.py (--labeler yonerge --drop-features energy).
  3. En az 2 oturum kaldıysa tools/compare_methods.py (LOSO). Tek oturumda
     karşılaştırma YAPILMAZ ve başarı oranı yazılmaz (özet bunu söyler).
  4. results/compare/<ad>_ozet.md: veri, az veri UYARILARI, W750 tablosu
     (yanlış susma, yakalama, ROC-AUC; tümü ve SORUYU CEVAPLA hariç; enerjili
     ve enerjisiz), eşik kaynağı ve tam raporun yolu.

Her adım ayrı bir Python sürecinde çalışır (torch ve LightGBM aynı süreçte
çalışamaz; bu araç ikisini de yüklemez).

Çalıştırma:
    python tools/train_and_compare.py
    python tools/train_and_compare.py --name yonerge_aralik --y4
"""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SETTINGS  # noqa: E402

TOOLS = Path(__file__).resolve().parent
LABELS_DIR = SETTINGS.base_dir / "results" / "labels"
SESSIONS_DIR = SETTINGS.base_dir / "results" / "sessions"
MODELS_DIR = SETTINGS.base_dir / "results" / "models"
COMPARE_DIR = SETTINGS.base_dir / "results" / "compare"
LABELER = "yonerge"
HEADER = "Tek konuşmacı, yönergeli veri: yalnızca hat denemesi"
SUMMARY_WINDOW_MS = 750.0
SUMMARY_METHODS = ("Y1", "Y2 öğrenilen", "Y2 sabit", "Y3", "Y4", "Y5")
SUBSET_TITLES = {"all": "tümü", "no_answer": "SORUYU CEVAPLA hariç"}


def find_sessions(labels_dir: Path = LABELS_DIR, sessions_dir: Path = SESSIONS_DIR) -> tuple:
    """Yönergeli oturumlar. Dönüş (kullanılabilir oturum adları,
    {oturum: neden} kullanılamayanlar)."""
    found, missing = [], {}
    for path in sorted(Path(labels_dir).glob(f"*_{LABELER}.csv")):
        name = path.name[: -len(f"_{LABELER}.csv")]
        with open(path, encoding="utf-8") as f:
            n = sum(1 for r in csv.DictReader(f) if r.get("label") and r["label"] != "unclear")
        absent = [ext for ext in (".jsonl", ".wav") if not (Path(sessions_dir) / f"{name}{ext}").exists()]
        if absent:
            missing[name] = f"dosya yok: {', '.join(absent)}"
        elif n == 0:
            missing[name] = "etiket yok"
        else:
            found.append(name)
    return found, missing


def run_step(cmd: list) -> None:
    """Bir aracı ayrı süreçte çalıştırır; çıktısı (uyarılar dahil) aynen görünür."""
    print(f"\n$ {' '.join(Path(c).name if i == 1 else c for i, c in enumerate(cmd))}", flush=True)
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise SystemExit(f"adım başarısız (çıkış {result.returncode}): {Path(cmd[1]).name}")


def _xn(row: dict, name: str) -> str:
    n = int(row.get(f"{name}_n") or 0)
    return "-" if not n else f"{row[f'{name}_x']}/{n}"


def _auc(row: dict) -> str:
    if not row.get("auc"):
        return "-"
    return f"{float(row['auc']):.2f} ({row['auc_pos']}/{row['auc_neg']})"


def render_summary(name: str, meta: dict, found: list, missing: dict, rows: list | None, report_path: Path | None) -> str:
    d, settings = meta["data"], meta.get("settings", {})
    lines = [f"# {HEADER}", "", f"Özet: `{name}` · {time.strftime('%Y-%m-%d %H:%M')} · git {settings.get('git_commit')}", ""]
    warnings = list(meta.get("warnings", []))
    if len(d["sessions"]) < 2:
        warnings.append("tek oturum: oturum bazlı karşılaştırma yapılamaz; başarı oranı HESAPLANMADI")
    if warnings:
        lines += ["**UYARI: SONUÇLAR GÜVENİLİR DEĞİL**", ""] + [f"- {w}" for w in warnings] + [""]
    lines += [f"Bulunan yönergeli oturum: {len(found) + len(missing)}; eğitimde: {len(d['sessions'])} "
              f"({', '.join(f'{s} ({n})' for s, n in sorted(d['sessions'].items()))})."]
    for s, why in sorted(missing.items()):
        lines.append(f"- dışarıda: {s} ({why})")
    for s, n in sorted(settings.get("excluded_small", {}).items()):
        lines.append(f"- dışarıda: {s} ({n} geçerli örnek < {settings.get('min_session_samples')})")
    lines += ["", f"Veri: {d['n_utterances']} konuşma; etiketler {d['labels']}; yönergeler {d['cue_types']}; "
              f"atlanan {d['skipped']}.",
              f"Eşik: yakalama >= %{100 * meta['target_catch']:.0f}, out-of-fold olasılıklardan "
              f"(kaynak: {', '.join(sorted({m['threshold_source'] for m in meta['models'].values()}))}).", ""]
    if rows is None:
        lines += ["Karşılaştırma yapılmadı (en az 2 oturum gerekir).", ""]
        return "\n".join(lines) + "\n"
    lines += [f"W{SUMMARY_WINDOW_MS:g}, LOSO (her oturum dışarıda): yanlış susma = geri bildirimde KES, "
              "yakalama = söz kesmede KES, ROC-AUC eşikten bağımsız (söz kesme / diğer).", ""]
    for variant in meta.get("variants", ["full"]):
        title = {"full": "enerjili", "no_energy": "enerjisiz"}.get(variant, variant)
        lines += [f"| yöntem ({title}) | " + " | ".join(f"yanlış susma, {t} | yakalama, {t} | AUC, {t}"
                                                       for t in SUBSET_TITLES.values()) + " |",
                  "|---" * (1 + 3 * len(SUBSET_TITLES)) + "|"]
        for method in SUMMARY_METHODS:
            cells = []
            for subset in SUBSET_TITLES:
                r = next((r for r in rows if r["method"] == method and r["variant"] == variant and r["subset"] == subset
                          and float(r["window_ms"]) == SUMMARY_WINDOW_MS), None)
                cells += ["-", "-", "-"] if r is None else [_xn(r, "false_stop"), _xn(r, "catch"), _auc(r)]
            if any(c != "-" for c in cells):
                lines.append(f"| {method} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [f"Tüm pencereler, %95 aralıklar, McNemar, özellik önemleri: `{report_path}`", ""]
    return "\n".join(lines) + "\n"


def main(argv=None, runner=run_step) -> dict:
    ap = argparse.ArgumentParser(description="Yönergeli oturumlar: eğit + karşılaştır + tek sayfalık özet.")
    ap.add_argument("--name", default="yonerge_tumu", help="results/models/<ad> ve özet adı")
    ap.add_argument("--labels-dir", type=Path, default=LABELS_DIR)
    ap.add_argument("--sessions-dir", type=Path, default=SESSIONS_DIR)
    ap.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    ap.add_argument("--out", type=Path, default=COMPARE_DIR)
    ap.add_argument("--y4", action="store_true", help="Y4 dil modeli hakemini de çalıştır (Ollama; önbellekli)")
    args = ap.parse_args(argv)

    found, missing = find_sessions(args.labels_dir, args.sessions_dir)
    print(f"yönergeli oturumlar: {', '.join(found) or '-'}")
    for s, why in missing.items():
        print(f"dışarıda: {s} ({why})")
    if not found:
        raise SystemExit("Kullanılabilir yönergeli oturum yok (results/labels/*_yonerge.csv + .jsonl + .wav).")
    model_dir = args.models_dir / args.name
    runner([sys.executable, str(TOOLS / "train_classifier.py"), *found, "--labeler", LABELER, "--labels-dir",
            str(args.labels_dir), "--name", args.name, "--out", str(args.models_dir), "--drop-features", "energy"])
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    rows, report_path = None, None
    if len(meta["data"]["sessions"]) >= 2:
        runner([sys.executable, str(TOOLS / "compare_methods.py"), str(model_dir), "--out", str(args.out)]
               + (["--y4"] if args.y4 else []))
        report_path = args.out / f"{args.name}.md"
        with open(args.out / f"{args.name}.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    summary = render_summary(args.name, meta, found, missing, rows, report_path)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.name}_ozet.md"
    path.write_text(summary, encoding="utf-8")
    print("\n" + summary + f"özet: {path}")
    return {"found": found, "missing": missing, "summary": summary, "path": path}


if __name__ == "__main__":
    main()
