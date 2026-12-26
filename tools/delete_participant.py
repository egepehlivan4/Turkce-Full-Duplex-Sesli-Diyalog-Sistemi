"""Katılımcıyı sil: kodun tüm kayıtları ve ondan türetilen dosyalar.

    python tools/delete_participant.py K01

Silinecekler önce listelenir; silmek için kodun yeniden yazılması istenir.
Parola GEREKMEZ (çekilme hakkı: parola bilinmese de silinebilir).
- results/deney/<kod>/            (şifreli ses, log, durum.json)
- results/labels/<kod>-*.csv      (etiketler)
- results/replay/<kod>-*.csv      (tekrar çıktıları)
- results/ altındaki şifreli CSV'ler (*.csv.enc, ör. analysis/<model>/hata_dokumu.csv.enc):
  katılımcı metni içerir ve parola gerekmeden satır çıkarılamaz -> dosyanın tamamı silinir
- results/ altındaki CSV'lerde session sütunu <kod>- ile başlayan satırlar
  (ör. dataset.csv, oof tahminleri): dosya o satırlar çıkarılarak yeniden yazılır.
Toplu analiz çıktıları (oranlar, grafikler) silinmez; analizi yeniden çalıştırın.
"""

import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import SETTINGS  # noqa: E402

CODE_RE = re.compile(r"^[KE]\d{2,3}$")


def plan(code: str, experiment_dir: Path, results_dir: Path) -> dict:
    """Silinecek klasör, dosyalar ve satır çıkarılacak CSV'ler (satır sayısıyla)."""
    prefix = f"{code}-"
    folder = Path(experiment_dir) / code
    files = sorted(set(Path(results_dir).glob(f"labels/{prefix}*.csv")) | set(Path(results_dir).glob(f"replay/{prefix}*.csv"))
                   | {f for f in Path(results_dir).rglob("*.csv.enc") if folder not in f.parents})
    rows = {}
    for path in Path(results_dir).rglob("*.csv"):
        if path in files or folder in path.parents:
            continue
        try:
            with open(path, encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames or "session" not in reader.fieldnames:
                    continue
                n = sum(1 for r in reader if (r.get("session") or "").startswith(prefix))
        except (OSError, UnicodeDecodeError, csv.Error):
            continue
        if n:
            rows[path] = n
    return {"folder": folder if folder.is_dir() else None, "files": files, "rows": rows}


def _drop_rows(path: Path, prefix: str) -> None:
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        keep = [r for r in reader if not (r.get("session") or "").startswith(prefix)]
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(keep)
    tmp.replace(path)


def delete(code: str, experiment_dir: Path, results_dir: Path, ask=input, out=print) -> bool:
    if not CODE_RE.match(code or ""):
        raise ValueError("kod biçimi: K01 ya da E01")
    p = plan(code, experiment_dir, results_dir)
    if not (p["folder"] or p["files"] or p["rows"]):
        out(f"{code}: silinecek bir şey yok.")
        return False
    out(f"{code} için SİLİNECEKLER (geri alınamaz):")
    if p["folder"]:
        n = sum(1 for x in p["folder"].rglob("*") if x.is_file())
        out(f"  klasör: {p['folder']} ({n} dosya: şifreli ses, log, durum)")
    for f in p["files"]:
        out(f"  dosya : {f}")
    for f, n in p["rows"].items():
        out(f"  satır : {f} içinden {n} satır")
    if ask(f"Silmek için kodu yeniden yazın ({code}): ").strip().upper() != code:
        out("Onay verilmedi; hiçbir şey silinmedi.")
        return False
    if p["folder"]:
        shutil.rmtree(p["folder"])
    for f in p["files"]:
        f.unlink()
    for f in p["rows"]:
        _drop_rows(f, f"{code}-")
    out(f"{code} silindi. Toplu analiz çıktılarını yeniden üretin (tools/final_analysis.py).")
    return True


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Katılımcının tüm kayıtlarını siler (önce onay ister).")
    ap.add_argument("kod", help="katılımcı kodu (K01) ya da ekip denemesi (E01)")
    ap.add_argument("--deney-klasoru", type=Path, default=SETTINGS.experiment_dir)
    ap.add_argument("--sonuclar", type=Path, default=SETTINGS.base_dir / "results")
    args = ap.parse_args(argv)
    delete(args.kod.strip().upper(), args.deney_klasoru, args.sonuclar)


if __name__ == "__main__":
    main()
