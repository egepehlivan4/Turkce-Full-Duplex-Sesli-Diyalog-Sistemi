"""
Y1 (yalnızca VAD), Y2 (süre eşiği), Y3 (bağlamsız sınıflandırıcı) ve Y5
(bağlama duyarlı sınıflandırıcı) AYNI örneklerde karşılaştırılır
(tools/train_classifier.py çıktısı: dataset.csv + oof.csv + meta.json).

  Y1  SPEECH_START'ta her zaman keser; gecikme = SPEECH_START - onset
  Y2  voiced_ms >= eşik; eşik Y3/Y5 ile AYNI oturum ayrımıyla (LOSO) yalnızca
      eğitim oturumlarında, yakalama >= hedef olan en yüksek eşik; gecikme = kesim
  Y3  LOSO tahmini; gecikme = kesim + özellik süresi (compute_ms) + tahmin süresi
  Y5  aynı, bağlam özellikleriyle

Metrikler (x/n ve %95 Wilson): yanlış susma (geri bildirimde INTERRUPT),
yakalama (söz kesmede INTERRUPT), "other"da susma, makro F1 (INTERRUPT /
IGNORE; Y3/Y5 için ayrıca 3 sınıf), karar gecikmesi (yakalanan söz
kesmelerde medyan / p95). Y3-Y5: geri bildirimlerde kesin McNemar testi ve en
önemli özellikler.

Çalıştırma:
    python tools/compare_methods.py results/models/yonerge1
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
import train_classifier as tc  # noqa: E402  (torch'suz; LightGBM yalnızca load_models'ta)
from config import SETTINGS  # noqa: E402

HEADER = "Tek konuşmacı, yönergeli veri: yalnızca hat denemesi"
METHODS = ("Y1", "Y2", "Y3", "Y5")
COMPARE_DIR = SETTINGS.base_dir / "results" / "compare"
TOP_FEATURES = 5


def mcnemar_exact(b: int, c: int) -> float:
    """İki taraflı kesin McNemar p değeri (uyuşmayan çiftler b, c; Binom(n, 0.5))."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def y2_decisions(samples: list, target: float) -> dict:
    """Y2 eşiği LOSO: her oturum için yalnızca DİĞER oturumların voiced_ms'i.
    Dönüş: (session, utt) -> (karar, eşik, kaynak)."""
    sessions = sorted({s["session"] for s in samples})
    out = {}
    for g in sessions:
        train = [s for s in samples if s["session"] != g] or samples
        source = "loso" if len(sessions) > 1 else "in_sample"
        y = np.array([tc.CLASSES.index(s["label"]) for s in train])
        thr, note = tc.choose_threshold(np.array([s["voiced_ms"] for s in train]), y, target)
        for s in samples:
            if s["session"] == g:
                decision = "INTERRUPT" if s["voiced_ms"] >= thr else "IGNORE"
                out[(s["session"], s["utt"])] = (decision, thr, source if note == "ok" else note)
    return out


def _rate(decisions: list, labels: list, label: str) -> tuple:
    idx = [i for i, l in enumerate(labels) if l == label]
    return sum(decisions[i] == "INTERRUPT" for i in idx), len(idx)


def macro_f1(truth: list, pred: list, classes) -> float | None:
    if not truth:
        return None
    scores = []
    for c in classes:
        tp = sum(t == c and p == c for t, p in zip(truth, pred))
        fp = sum(t != c and p == c for t, p in zip(truth, pred))
        fn = sum(t == c and p != c for t, p in zip(truth, pred))
        scores.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return sum(scores) / len(scores)


def method_row(method: str, window: float, labels: list, decisions: list, latency: list, pred3=None) -> dict:
    row = {"method": method, "window_ms": window, "n": len(labels)}
    for name, label in (("false_stop", "backchannel"), ("catch", "interruption"), ("other_stop", "other")):
        x, n = _rate(decisions, labels, label)
        lo, hi = ev.wilson(x, n)
        row.update({f"{name}_x": x, f"{name}_n": n, f"{name}_lo": lo, f"{name}_hi": hi})
    truth = ["INTERRUPT" if l == "interruption" else "IGNORE" for l in labels]
    row["macro_f1"] = macro_f1(truth, decisions, ("INTERRUPT", "IGNORE"))
    row["macro_f1_3class"] = macro_f1(labels, pred3, tc.CLASSES) if pred3 is not None else None
    caught = [lat for lat, l, d in zip(latency, labels, decisions) if l == "interruption" and d == "INTERRUPT"]
    row["latency_n"] = len(caught)
    row["latency_median_ms"] = ev.percentile(caught, 50)
    row["latency_p95_ms"] = ev.percentile(caught, 95)
    return row


def compare(samples: list, oof: list, target: float) -> tuple:
    """Pencere başına dört yöntem, aynı örnekler. Dönüş (satırlar, mcnemar)."""
    by_key = {}
    for r in oof:
        by_key[(r["set"], float(r["window_ms"]), r["session"], int(r["utt"]))] = r
    rows, tests = [], []
    for w in sorted({s["window_ms"] for s in samples}):
        part = [s for s in samples if s["window_ms"] == w and all((m, w, s["session"], s["utt"]) in by_key for m in tc.SETS)]
        if not part:
            continue
        labels = [s["label"] for s in part]
        rows.append(method_row("Y1", w, labels, ["INTERRUPT"] * len(part), [s["start_ms"] - s["onset_ms"] for s in part]))
        y2 = y2_decisions(part, target)
        rows.append(method_row("Y2", w, labels, [y2[(s["session"], s["utt"])][0] for s in part], [s["cut_ms"] for s in part]))
        rows[-1]["y2_thresholds_ms"] = sorted({round(v[1], 1) for v in y2.values()})
        decisions = {}
        for method, name in (("Y3", "y3"), ("Y5", "y5")):
            o = [by_key[(name, w, s["session"], s["utt"])] for s in part]
            decisions[method] = [r["decision"] for r in o]
            latency = [s["cut_ms"] + s["compute_ms"] + float(r["predict_ms"]) for s, r in zip(part, o)]
            rows.append(method_row(method, w, labels, decisions[method], latency, [r["pred_class"] for r in o]))
        back = [i for i, l in enumerate(labels) if l == "backchannel"]
        b = sum(decisions["Y3"][i] == "INTERRUPT" and decisions["Y5"][i] != "INTERRUPT" for i in back)
        c = sum(decisions["Y3"][i] != "INTERRUPT" and decisions["Y5"][i] == "INTERRUPT" for i in back)
        tests.append({"window_ms": w, "n_backchannel": len(back), "y3_only_stop": b, "y5_only_stop": c,
                      "p": mcnemar_exact(b, c)})
    return rows, tests


def top_features(meta: dict) -> dict:
    out = {}
    for info in meta["models"].values():
        out[(info["set"], float(info["window_ms"]))] = list(info["importance_gain"].items())[:TOP_FEATURES]
    return out


def _xn(row, name) -> str:
    x, n, lo, hi = row[f"{name}_x"], row[f"{name}_n"], row[f"{name}_lo"], row[f"{name}_hi"]
    if not n:
        return "-"
    return f"{x}/{n} (%{100 * x / n:.0f}; %{100 * lo:.0f}-{100 * hi:.0f})"


def _ms(v) -> str:
    return "-" if v is None else f"{v:.0f}"


def _f(v) -> str:
    return "-" if v is None else f"{v:.2f}"


def render(meta: dict, rows: list, tests: list, top: dict) -> str:
    lines = [f"# {HEADER}", ""]
    d = meta["data"]
    lines.append(
        f"Veri: {d['n_utterances']} konuşma, {len(d['sessions'])} oturum; etiketler {d['labels']}; "
        f"yönergeler {d['cue_types']}. Değerlendirme LOSO (oturum dışarıda), eşik hedefi yakalama >= "
        f"%{100 * meta['target_catch']:.0f} (yalnızca eğitim oturumlarında)."
    )
    for w in meta.get("warnings", []):
        lines.append(f"**UYARI:** {w}")
    lines += ["", "| W | yöntem | yanlış susma | yakalama | other'da susma | makro F1 (2 / 3 sınıf) | gecikme medyan / p95 ms (n) |",
              "|---|---|---|---|---|---|---|"]
    for r in rows:
        extra = f" eşik {r['y2_thresholds_ms']} ms" if r["method"] == "Y2" else ""
        lines.append(
            f"| {r['window_ms']:g} | {r['method']}{extra} | {_xn(r, 'false_stop')} | {_xn(r, 'catch')} | "
            f"{_xn(r, 'other_stop')} | {_f(r['macro_f1'])} / {_f(r['macro_f1_3class'])} | "
            f"{_ms(r['latency_median_ms'])} / {_ms(r['latency_p95_ms'])} ({r['latency_n']}) |"
        )
    lines += ["", "Gecikme: onset'ten (ses akışı) karar anına; Y1 SPEECH_START, Y2 kesim, Y3/Y5 kesim + özellik + "
              "tahmin süresi. Ana döngü gecikmesi dahil DEĞİL (canlı ölçüm değil).", "",
              "## Y3 - Y5: geri bildirimlerde kesin McNemar", "",
              "| W | geri bildirim | yalnızca Y3 susturdu | yalnızca Y5 susturdu | p |", "|---|---|---|---|---|"]
    for t in tests:
        lines.append(f"| {t['window_ms']:g} | {t['n_backchannel']} | {t['y3_only_stop']} | {t['y5_only_stop']} | {t['p']:.3f} |")
    lines += ["", "## En önemli özellikler (gain, tüm veriyle eğitilen model)", ""]
    for (name, w), items in sorted(top.items()):
        lines.append(f"- {name.upper()} W{w:g}: " + ", ".join(f"{n} ({g:.1f})" for n, g in items))
    return "\n".join(lines) + "\n"


CSV_FIELDS = ["method", "window_ms", "n", "false_stop_x", "false_stop_n", "false_stop_lo", "false_stop_hi", "catch_x",
              "catch_n", "catch_lo", "catch_hi", "other_stop_x", "other_stop_n", "other_stop_lo", "other_stop_hi",
              "macro_f1", "macro_f1_3class", "latency_n", "latency_median_ms", "latency_p95_ms", "y2_thresholds_ms"]


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Y1/Y2/Y3/Y5 karşılaştırması (aynı örnekler, LOSO).")
    ap.add_argument("model_dir", type=Path, help="results/models/<ad>")
    ap.add_argument("--out", type=Path, default=COMPARE_DIR)
    args = ap.parse_args(argv)
    meta, _ = tc.load_models(args.model_dir)  # kod/özellik uyuşmazlığında açık hata
    samples = tc.read_dataset(args.model_dir / "dataset.csv")
    oof = ev.read_csv(args.model_dir / "oof.csv")
    print(HEADER)
    tc.warn_banner(meta.get("warnings", []))
    rows, tests = compare(samples, oof, meta["target_catch"])
    if not rows:
        raise SystemExit("Karşılaştırılacak LOSO tahmini yok (en az 2 oturum gerekir).")
    report = render(meta, rows, tests, top_features(meta))
    print(report)
    args.out.mkdir(parents=True, exist_ok=True)
    name = Path(args.model_dir).name
    (args.out / f"{name}.md").write_text(report, encoding="utf-8")
    with open(args.out / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"rapor: {args.out / f'{name}.md'}")
    return {"rows": rows, "mcnemar": tests, "report": report}


if __name__ == "__main__":
    main()
