"""Veri hattı uçtan uca, YAPAY seslerle (gerçek konuşma ve gerçek model YOK; sahte arka uç).

Tüm adımlar gerçek komut satırından, ayrı süreçlerde çalışır (python -m data_pipeline ...):
synthetic -> prepare -> (yarıda kesme + devam) -> diarize -> candidates -> transcribe ->
autolabel -> features -> dataset (+ kestirme denetimi) -> train_classifier --from-dataset
(torch'suz alt süreç) -> split -> label (iki yapay etiketleyici, stdin) -> kappa ->
cloud (kuru) -> share -> pilot. Otomatik etiketler yapay doğrulukla karşılaştırılır.

  python tests/e2e/veri_hatti_yapay.py [--keep KLASÖR] [--sources 12] [--events 30]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def run(args: list, data: Path, stdin: str | None = None, ok=(0,)) -> str:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, *args, *(["--data-dir", str(data)] if args[:2] == ["-m", "data_pipeline"] else [])],
                       cwd=ROOT, env=env, input=stdin, capture_output=True, text=True, encoding="utf-8")
    if r.returncode not in ok:
        raise SystemExit(f"BAŞARISIZ ({r.returncode}): {' '.join(args)}\n{r.stdout}\n{r.stderr}")
    return r.stdout + r.stderr


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=Path, default=None)
    ap.add_argument("--sources", type=int, default=20)
    ap.add_argument("--events", type=int, default=36)
    a = ap.parse_args(argv)
    tmp = tempfile.TemporaryDirectory()
    data = a.keep or Path(tmp.name)
    data.mkdir(parents=True, exist_ok=True)
    report = {}
    from data_pipeline import synthetic
    from data_pipeline.sources import FIELDS

    extra = [{"source_id": "izinsiz", "url": "https://example.org/izinsiz", "kind": "tartisma", "license": "?",
              "permission": "", "local_path": "raw/yapay_00.wav", "channels": "", "notes": "izin boş: işlenmemeli"}]
    synthetic.write_dataset_dir(data, a.sources, a.events, extra_rows=extra)
    assert set(FIELDS)
    dp = ["-m", "data_pipeline"]
    out = run(dp + ["prepare", "--only", "yapay_00"], data)  # yarıda kalmış gibi: yalnızca bir kaynak
    out = run(dp + ["prepare"], data)
    assert "ATLANDI izinsiz" in out and "prepare yapay_00: atlandı (hazır)" in out, out
    for step in ("diarize", "candidates", "transcribe", "autolabel", "features"):
        out = run(dp + [step, "--backend", "fake"] if step in ("diarize", "transcribe", "features") else dp + [step], data)
    # otomatik etiket x yapay doğruluk
    agree = total = 0
    for sid in sorted(p.name for p in (data / "work").iterdir()):
        labels = json.loads((data / "work" / sid / "labels_auto.json").read_text(encoding="utf-8"))["labels"]
        truth = json.loads((data / "raw" / f"{sid}.truth.json").read_text(encoding="utf-8"))
        for x in labels:
            t = [y for y in truth if abs(y["onset_s"] - x["onset_s"]) < 0.15]
            if t:
                total += 1
                agree += t[0]["label"] == x["label"]
    report["autolabel_vs_truth"] = f"{agree}/{total}"
    out = run(dp + ["dataset", "--name", "yapay"], data)
    audit = (data / "datasets" / "yapay" / "audit.md").read_text(encoding="utf-8")
    assert "doğal veride AÇIK" in audit
    report["audit_warnings"] = json.loads((data / "datasets" / "yapay" / "audit.json").read_text(encoding="utf-8"))["warnings"]
    out = run(["tools/train_classifier.py", "--from-dataset", str(data / "datasets" / "yapay")], data)
    report["train"] = "meta.json" if (data / "datasets" / "yapay" / "meta.json").exists() else out[-400:]
    out = run(dp + ["split", "--name", "b1"], data, ok=(0, 1))
    plan = json.loads((data / "splits" / "b1.json").read_text(encoding="utf-8"))
    report["split"] = {"ok": plan["ok"], "deficits": plan["deficits"], "sizes": plan["sizes"]}
    for sid in ("yapay_00", "yapay_01", "yapay_02"):  # >= 100 ortak örnek için üç kaynak
        n = len(json.loads((data / "work" / sid / "candidates.json").read_text(encoding="utf-8"))["candidates"])
        keys = ("bsdbsdbx" * n)[:n]
        other = "".join("s" if i % 6 == 5 and k == "b" else k for i, k in enumerate(keys))  # ikinci etiketleyici çoğunlukla uyuşur
        for labeler, ans in (("yapay1", keys), ("yapay2", other)):
            stdin = "\n".join(ans) + "\nq\n"
            run(["-c", "import sys; sys.path.insert(0, '.');"
                       "from data_pipeline import labeling;"
                       f"labeling.label_source(__import__('pathlib').Path(r'{data}'), '{sid}', '{labeler}', play=lambda a, sr: None)"],
                data, stdin=stdin)
    out = run(dp + ["kappa", "--labelers", "yapay1", "yapay2"], data, ok=(0, 1))
    report["kappa"] = out.strip().splitlines()[-2:]
    out = run(dp + ["cloud", "--run", "r1"], data)
    assert "KURU ÇALIŞTIRMA" in out, out
    assert not (data / "cloud" / "r1" / "responses.jsonl").exists()
    report["cloud"] = out.strip().splitlines()[-1]
    out = run(dp + ["share", "--name", "paylasim", "--labels", "yapay1"], data)
    report["share"] = out.strip().splitlines()[-1]
    out = run(dp + ["pilot", "--backend", "fake"], data)
    report["pilot"] = json.loads((data / "pilot" / "pilot.json").read_text(encoding="utf-8"))
    report["pilot"] = {k: report["pilot"][k] for k in ("precision", "recall", "n_matched", "label_agreement")}
    print(json.dumps(report, ensure_ascii=False, indent=1))
    tmp.cleanup()
    return report


if __name__ == "__main__":
    main()
