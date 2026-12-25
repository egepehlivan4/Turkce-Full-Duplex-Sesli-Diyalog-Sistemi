"""
Y1 (yalnızca VAD), Y2 (süre eşiği), Y3 (bağlamsız sınıflandırıcı) ve Y5
(bağlama duyarlı sınıflandırıcı) AYNI örneklerde karşılaştırılır
(tools/train_classifier.py çıktısı: dataset.csv + oof.csv + meta.json).

  Y1        SPEECH_START'ta her zaman keser; gecikme = SPEECH_START - onset
  Y2 öğr.   voiced_ms >= eşik; eşik Y3/Y5 ile AYNI oturum ayrımıyla (LOSO)
            yalnızca eğitim oturumlarında, yakalama >= hedef olan en yüksek eşik
            (tc.choose_threshold). voiced_ms öğrenilmiş bir skor olmadığı için
            eğitim örneklerindeki değeri zaten out-of-fold'dur.
  Y2 600    sabit eşik (BARGE_IN_MIN_DURATION_MS; canlı Y2); gecikme = kesim
  Y3 / Y5   LOSO tahmini; eşik train_classifier.oof_threshold ile (eğitim
            kısmının out-of-fold olasılıkları; >= 3 oturum oturum bazlı, daha
            az sınıf dengeli 5 katlı); gecikme = kesim + özellik + tahmin
  Y4        (--y4) dil modeli hakemi (modules/llm_judge.py), yalnızca W750;
            gecikme = kesim + ölçülen yanıt süresi. Geçersiz çıktı ve hata ayrı
            sayılır; oranlar yalnızca geçerli cevaplı örneklerden (x/n'de n).

Her tablo iki alt kümede verilir: tümü ve SORUYU CEVAPLA hariç (bu yönergeler
hem eğitimden hem testten çıkarılmış modellerle; yönerge yalnızca soru
cümlesinden sonra çıktığı için bağlamı ele verir). train_classifier
--drop-features energy ile eğitildiyse enerjili ve enerjisiz ayrı gösterilir.

Metrikler (x/n ve %95 Wilson): yanlış susma (geri bildirimde INTERRUPT),
yakalama (söz kesmede INTERRUPT), "other"da susma, makro F1 (INTERRUPT /
IGNORE; Y3/Y5 için ayrıca 3 sınıf), karar gecikmesi (yakalanan söz
kesmelerde medyan / p95). Ek: soru bağlamındaki geri bildirimlerde
(ctx_prev_is_question ya da ctx_current_is_question = 1) yanlış susma. Y3-Y5:
geri bildirimlerde kesin McNemar ve en önemli özellikler.

Uygulama modu (--apply): eğitilmiş modeli (ör. tek oturumluk demo) eğitimde
KULLANILMAMIŞ oturumların dataset.csv'sinde dener; Y1, Y2 (eğitim verisinden
öğrenilen eşik + sabit), Y3, Y4, Y5 x/n ve örnek başına kararlar. Y3/Y5
kararı modules/tree_model ile (canlı strateji ve replay ile aynı yol).

Çalıştırma:
    python tools/compare_methods.py results/models/yonerge1
    python tools/compare_methods.py results/models/demo2 --apply results/datasets/ege_eski --y4
"""

import argparse
import csv
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
import train_classifier as tc  # noqa: E402  (torch'suz; LightGBM yalnızca load_models'ta)
from config import SETTINGS  # noqa: E402

HEADER = "Tek konuşmacı, yönergeli veri: yalnızca hat denemesi"
METHODS = ("Y1", "Y2 öğrenilen", "Y2 sabit", "Y3", "Y5")
Y4_WINDOW_MS = 750.0
COMPARE_DIR = SETTINGS.base_dir / "results" / "compare"
VARIANT_SHORT = {"no_energy": "enerjisiz"}
TOP_FEATURES = 5
SUBSET_TITLES = {"all": "Tümü", "no_answer": "SORUYU CEVAPLA hariç (eğitim ve test)"}


def variant_title(variant: str) -> str:
    return "tüm özellikler" if variant == "full" else f"{variant[3:]} özellikleri olmadan"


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


def question_context(sample: dict) -> bool:
    """Karar anında asistan soru cümlesindeydi ya da soru cümlesinden hemen sonraydı."""
    return any(sample.get(k) == 1.0 for k in ("ctx_prev_is_question", "ctx_current_is_question"))


def rate(decisions: list, mask: list) -> dict:
    idx = [i for i, m in enumerate(mask) if m]
    x, n = sum(decisions[i] == "INTERRUPT" for i in idx), len(idx)
    lo, hi = ev.wilson(x, n)
    return {"x": x, "n": n, "lo": lo, "hi": hi}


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


def roc_auc(scores: list, positive: list) -> tuple:
    """Eşikten bağımsız ayırma gücü: P(skor_pozitif > skor_negatif), eşitlik
    1/2 (Mann-Whitney). Dönüş (auc ya da None, n_pozitif, n_negatif)."""
    pairs = [(float(v), bool(p)) for v, p in zip(scores, positive) if not math.isnan(float(v))]
    pos = np.array([v for v, p in pairs if p])
    neg = np.array([v for v, p in pairs if not p])
    if not len(pos) or not len(neg):
        return None, len(pos), len(neg)
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg))), len(pos), len(neg)


def method_row(method: str, window: float, samples: list, decisions: list, latency: list, pred3=None,
               scores=None) -> dict:
    """scores: eşikten bağımsız skor (Y2 voiced_ms, Y3/Y5 P(interruption));
    varsa ROC-AUC (interruption'a karşı diğer sınıflar)."""
    labels = [s["label"] for s in samples]
    row = {"method": method, "window_ms": window, "n": len(labels)}
    if scores is not None:
        row["auc"], row["auc_pos"], row["auc_neg"] = roc_auc(scores, [l == "interruption" for l in labels])
    for name, label in (("false_stop", "backchannel"), ("catch", "interruption"), ("other_stop", "other")):
        for k, v in rate(decisions, [l == label for l in labels]).items():
            row[f"{name}_{k}"] = v
    q = rate(decisions, [l == "backchannel" and question_context(s) for l, s in zip(labels, samples)])
    row.update({f"q_false_stop_{k}": v for k, v in q.items()})
    truth = ["INTERRUPT" if l == "interruption" else "IGNORE" for l in labels]
    row["macro_f1"] = macro_f1(truth, decisions, ("INTERRUPT", "IGNORE"))
    row["macro_f1_3class"] = macro_f1(labels, pred3, tc.CLASSES) if pred3 is not None else None
    caught = [lat for lat, l, d in zip(latency, labels, decisions) if l == "interruption" and d == "INTERRUPT"]
    row["latency_n"] = len(caught)
    row["latency_median_ms"] = ev.percentile(caught, 50)
    row["latency_p95_ms"] = ev.percentile(caught, 95)
    return row


def baseline_rows(part: list, w: float, target: float, fixed_ms: float) -> list:
    """Y1, Y2 (öğrenilen, LOSO) ve Y2 (sabit eşik) satırları."""
    rows = [method_row("Y1", w, part, ["INTERRUPT"] * len(part), [s["start_ms"] - s["onset_ms"] for s in part])]
    y2 = y2_decisions(part, target)
    rows.append(method_row("Y2 öğrenilen", w, part, [y2[(s["session"], s["utt"])][0] for s in part],
                           [s["cut_ms"] for s in part], scores=[s["voiced_ms"] for s in part]))
    rows[-1]["y2_thresholds_ms"] = sorted({round(v[1], 1) for v in y2.values()})
    fixed = ["INTERRUPT" if s["voiced_ms"] >= fixed_ms else "IGNORE" for s in part]
    rows.append(method_row("Y2 sabit", w, part, fixed, [s["cut_ms"] for s in part]))
    rows[-1]["y2_thresholds_ms"] = [fixed_ms]
    return rows


def y4_rows(part: list, w: float, judge) -> tuple:
    """Y4 satırı ve örnek başına hakem sonuçları."""
    from modules.llm_judge import decision

    missing = [c for c in tc.TEXT_COLUMNS if c not in part[0]]
    if missing:
        raise SystemExit(f"dataset.csv'de Y4 için metin sütunları yok ({', '.join(missing)}): modeli yeniden eğitin")
    results = [judge.judge(s["ctx_prev_sentence"] or None, s["ctx_current_spoken"] or None, s["asr_text"] or None)
               for s in part]
    valid = [i for i, j in enumerate(results) if j.status == "ok"]
    row = method_row("Y4", w, [part[i] for i in valid], [decision(results[i]) for i in valid],
                     [part[i]["cut_ms"] + results[i].response_ms for i in valid],
                     [results[i].label for i in valid])
    times = [j.response_ms for j in results if j.response_ms is not None]
    row.update(y4_total=len(part), y4_invalid=sum(j.status == "invalid" for j in results),
               y4_error=sum(j.status == "error" for j in results),
               y4_response_median_ms=ev.percentile(times, 50), y4_response_p95_ms=ev.percentile(times, 95),
               y4_response_max_ms=max(times) if times else None)
    details = [{"session": s["session"], "utt": s["utt"], "label": s["label"], "cue_type": s.get("cue_type", ""),
                "asr_text": s["asr_text"], "y4_status": j.status, "y4_label": j.label, "y4_raw": j.raw,
                "y4_response_ms": j.response_ms, "y4_cached": j.cached, "y4_error": j.error}
               for s, j in zip(part, results)]
    return row, details


def compare(samples: list, oof: list, target: float, variant: str = "full", subset: str = "all",
            fixed_ms: float | None = None, judge=None, y4_details: list | None = None) -> tuple:
    """Bir bölüm (varyant x alt küme) için pencere başına yöntemler, aynı
    örnekler. Dönüş (satırlar, mcnemar)."""
    fixed_ms = float(SETTINGS.barge_in_min_duration_ms if fixed_ms is None else fixed_ms)
    by_key = {}
    for r in oof:
        if r.get("variant", "full") == variant and r.get("subset", "all") == subset:
            by_key[(r["set"], float(r["window_ms"]), r["session"], int(r["utt"]))] = r
    keep = tc.SUBSETS[subset]
    rows, tests = [], []
    for w in sorted({s["window_ms"] for s in samples}):
        part = [s for s in samples if s["window_ms"] == w and keep(s)
                and all((m, w, s["session"], s["utt"]) in by_key for m in tc.SETS)]
        if not part:
            continue
        rows.extend(baseline_rows(part, w, target, fixed_ms))
        if judge is not None and w == Y4_WINDOW_MS:
            row, details = y4_rows(part, w, judge)
            rows.append(row)
            if y4_details is not None:
                y4_details.extend(details)
        decisions = {}
        for method, name in (("Y3", "y3"), ("Y5", "y5")):
            o = [by_key[(name, w, s["session"], s["utt"])] for s in part]
            decisions[method] = [r["decision"] for r in o]
            latency = [s["cut_ms"] + s["compute_ms"] + float(r["predict_ms"]) for s, r in zip(part, o)]
            rows.append(method_row(method, w, part, decisions[method], latency, [r["pred_class"] for r in o],
                                   scores=[float(r["p_interruption"]) for r in o]))
        tests.append(mcnemar_row(w, part, decisions["Y3"], decisions["Y5"]))
    for r in rows:
        r.update(variant=variant, subset=subset)
    return rows, tests


def mcnemar_row(w: float, part: list, d3: list, d5: list) -> dict:
    back = [i for i, s in enumerate(part) if s["label"] == "backchannel"]
    b = sum(d3[i] == "INTERRUPT" and d5[i] != "INTERRUPT" for i in back)
    c = sum(d3[i] != "INTERRUPT" and d5[i] == "INTERRUPT" for i in back)
    return {"window_ms": w, "n_backchannel": len(back), "y3_only_stop": b, "y5_only_stop": c, "p": mcnemar_exact(b, c)}


def top_features(meta: dict, variant: str, subset: str) -> dict:
    out = {}
    for info in meta["models"].values():
        if info.get("variant", "full") == variant and info.get("subset", "all") == subset:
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


def _method_label(r: dict) -> str:
    if r["method"] == "Y4":
        return f"Y4 (geçerli {r['n']}/{r['y4_total']}; geçersiz {r['y4_invalid']}, hata {r['y4_error']})"
    if r["method"].startswith("Y2"):
        return f"{r['method']} (eşik {', '.join(f'{t:g}' for t in r['y2_thresholds_ms'])} ms)"
    return r["method"]


def render_table(rows: list) -> list:
    lines = ["| W | yöntem | yanlış susma | yakalama | other'da susma | makro F1 (2 / 3 sınıf) | gecikme medyan / p95 ms (n) |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['window_ms']:g} | {_method_label(r)} | {_xn(r, 'false_stop')} | {_xn(r, 'catch')} | "
            f"{_xn(r, 'other_stop')} | {_f(r['macro_f1'])} / {_f(r['macro_f1_3class'])} | "
            f"{_ms(r['latency_median_ms'])} / {_ms(r['latency_p95_ms'])} ({r['latency_n']}) |"
        )
    for r in rows:
        if r["method"] == "Y4":
            lines += ["", f"Y4 LLM yanıt süresi (ölçülen, {r['y4_total']} istek): medyan {_ms(r['y4_response_median_ms'])}"
                      f" ms, p95 {_ms(r['y4_response_p95_ms'])} ms, en çok {_ms(r['y4_response_max_ms'])} ms."]
    lines += render_auc(rows)
    q = [r for r in rows if r["method"].startswith(("Y3", "Y5", "Y4"))]
    lines += ["", "Soru bağlamındaki geri bildirimlerde yanlış susma (karar anında ctx_prev_is_question ya da "
              "ctx_current_is_question = 1):", "", "| W | yöntem | yanlış susma |", "|---|---|---|"]
    lines += [f"| {r['window_ms']:g} | {r['method']} | {_xn(r, 'q_false_stop')} |" for r in q]
    return lines


def _auc_label(r: dict) -> str:
    return "Y2 (voiced_ms)" if r["method"].startswith("Y2") else f"{r['method']} (P(interruption))"


def render_auc(rows: list) -> list:
    scored = [r for r in rows if "auc" in r]
    if not scored:
        return []
    lines = ["", "Eşikten bağımsız ayırma gücü (ROC-AUC; söz kesme / diğer sınıflar; 0.5 = şans):", "",
             "| W | skor | ROC-AUC | örnek (söz kesme / diğer) |", "|---|---|---|---|"]
    for r in scored:
        lines.append(f"| {r['window_ms']:g} | {_auc_label(r)} | {_f(r['auc'])} | {r['auc_pos']} / {r['auc_neg']} |")
    return lines


def render_section(title: str, rows: list, tests: list, top: dict) -> list:
    lines = [f"## {title}", ""] + render_table(rows)
    lines += ["", "Y3 - Y5, geri bildirimlerde kesin McNemar:", "",
              "| W | geri bildirim | yalnızca Y3 susturdu | yalnızca Y5 susturdu | p |", "|---|---|---|---|---|"]
    for t in tests:
        lines.append(f"| {t['window_ms']:g} | {t['n_backchannel']} | {t['y3_only_stop']} | {t['y5_only_stop']} | {t['p']:.3f} |")
    lines += ["", "Örnek başına P(interruption) (LOSO): modelin oof.csv dosyası (p_interruption, threshold).", "",
              "En önemli özellikler (gain, bu bölümün tüm verisiyle eğitilen model):", ""]
    for (name, w), items in sorted(top.items()):
        lines.append(f"- {name.upper()} W{w:g}: " + ", ".join(f"{n} ({g:.1f})" for n, g in items))
    return lines + [""]


def render_header(meta: dict) -> list:
    d = meta["data"]
    lines = [f"# {HEADER}", "",
             f"Veri: {d['n_utterances']} konuşma, {len(d['sessions'])} oturum; etiketler {d['labels']}; "
             f"yönergeler {d['cue_types']}. Değerlendirme LOSO (oturum dışarıda), eşik hedefi yakalama >= "
             f"%{100 * meta['target_catch']:.0f}: yalnızca eğitim oturumlarının out-of-fold olasılıklarından "
             f"(>= {tc.GROUP_CV_MIN_SESSIONS} oturum: oturum bazlı iç CV; daha az: sınıf dengeli {tc.N_FOLDS} katlı)."]
    lines += [f"**UYARI:** {w}" for w in meta.get("warnings", [])]
    lines += ["", "Gecikme: onset'ten (ses akışı) karar anına; Y1 SPEECH_START, Y2 kesim, Y3/Y5 kesim + özellik + "
              "tahmin süresi, Y4 kesim + ölçülen LLM yanıt süresi. Ana döngü gecikmesi dahil DEĞİL (canlı ölçüm "
              "değil).", ""]
    return lines


def render(meta: dict, sections: list) -> str:
    """sections: [(variant, subset, rows, tests)]."""
    lines = render_header(meta)
    for variant, subset, rows, tests in sections:
        title = f"{SUBSET_TITLES[subset]} · {variant_title(variant)}"
        lines += render_section(title, rows, tests, top_features(meta, variant, subset))
    return "\n".join(lines) + "\n"


CSV_FIELDS = ["variant", "subset", "method", "window_ms", "n"] + [
    f"{m}_{k}" for m in ("false_stop", "catch", "other_stop", "q_false_stop") for k in ("x", "n", "lo", "hi")
] + ["auc", "auc_pos", "auc_neg", "macro_f1", "macro_f1_3class", "latency_n", "latency_median_ms", "latency_p95_ms", "y2_thresholds_ms",
       "y4_total", "y4_invalid", "y4_error", "y4_response_median_ms", "y4_response_p95_ms", "y4_response_max_ms"]
Y4_FIELDS = ["session", "utt", "label", "cue_type", "asr_text", "y4_status", "y4_label", "y4_raw", "y4_response_ms",
             "y4_cached", "y4_error"]


def write_outputs(out_dir: Path, name: str, report: str, rows: list, y4_details: list | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if y4_details:
        unique = list({(d["session"], d["utt"]): d for d in y4_details}.values())
        tc.write_rows(out_dir / f"{name}_y4.csv", unique, Y4_FIELDS)
    (out_dir / f"{name}.md").write_text(report, encoding="utf-8")
    with open(out_dir / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return out_dir / f"{name}.md"


# --- başka oturumlarda uygulama (eğitimde kullanılmamış) ---------------------


def apply_model(samples: list, model_dir: Path, feature_set: str, variant: str = "full") -> dict:
    """Ağaç modeliyle (lightgbm'siz; canlı ContextStrategy/AcousticStrategy
    ile aynı yol) karar. Dönüş (session, utt, W) -> (karar, P(interruption), eşik, sınıf)."""
    from modules.tree_model import load_model_dir

    meta, models = load_model_dir(model_dir, feature_set, variant)
    k = meta["classes"].index("interruption")
    out = {}
    for s in samples:
        if s["window_ms"] not in models:
            continue
        model, thr, names = models[s["window_ms"]]
        p = model.predict_proba(np.array([[s[n] for n in names]]))[0]
        out[(s["session"], s["utt"], s["window_ms"])] = (
            "INTERRUPT" if p[k] >= thr else "IGNORE", float(p[k]), thr, meta["classes"][int(np.argmax(p))]
        )
    return out


def method_name(method: str, variant: str) -> str:
    return method if variant == "full" else f"{method} {VARIANT_SHORT.get(variant, variant)}"


def apply_rows(train: list, test: list, model_dir: Path, target: float, fixed_ms: float, judge=None,
               variants=("full",)) -> tuple:
    """Y1, Y2 (eğitim verisinden öğrenilen ve sabit), Y3, Y4, Y5 (her
    varyant: enerjili / enerjisiz) test örneklerinde. Dönüş (satırlar,
    örnek başına kararlar ve olasılıklar)."""
    decided = {(name, v): apply_model(test, model_dir, name, v) for name in tc.SETS for v in variants}
    rows, per_sample = [], {}
    for w in sorted({s["window_ms"] for s in test}):
        part = [s for s in test if s["window_ms"] == w]
        tr = [s for s in train if s["window_ms"] == w]
        y = np.array([tc.CLASSES.index(s["label"]) for s in tr])
        thr, _ = tc.choose_threshold(np.array([s["voiced_ms"] for s in tr]), y, target)
        learned = ["INTERRUPT" if s["voiced_ms"] >= thr else "IGNORE" for s in part]
        fixed = ["INTERRUPT" if s["voiced_ms"] >= fixed_ms else "IGNORE" for s in part]
        rows.append(method_row("Y1", w, part, ["INTERRUPT"] * len(part), [s["start_ms"] - s["onset_ms"] for s in part]))
        rows.append(dict(method_row("Y2 öğrenilen", w, part, learned, [s["cut_ms"] for s in part],
                                    scores=[s["voiced_ms"] for s in part]), y2_thresholds_ms=[round(thr, 1)]))
        rows.append(dict(method_row("Y2 sabit", w, part, fixed, [s["cut_ms"] for s in part]), y2_thresholds_ms=[fixed_ms]))
        for i, s in enumerate(part):
            entry = per_sample.setdefault((s["session"], s["utt"]), {})
            entry["sample"] = s  # en büyük pencerenin örneği kalır (tablo W750 metnini gösterir)
            entry[w] = {"Y1": "INTERRUPT", "Y2 öğrenilen": learned[i], "Y2 sabit": fixed[i]}
        if judge is not None and w == Y4_WINDOW_MS:
            row, details = y4_rows(part, w, judge)
            rows.append(row)
            for s, d in zip(part, details):
                per_sample[(s["session"], s["utt"])][w].update(
                    Y4=({"interruption": "INTERRUPT"}.get(d["y4_label"], "IGNORE") if d["y4_status"] == "ok"
                        else d["y4_status"]), y4_raw=d["y4_raw"], y4_response_ms=d["y4_response_ms"])
        for v in variants:
            for method, name in (("Y3", "y3"), ("Y5", "y5")):
                m = method_name(method, v)
                res = [decided[(name, v)][(s["session"], s["utt"], w)] for s in part]
                rows.append(method_row(m, w, part, [r[0] for r in res], [s["cut_ms"] + s["compute_ms"] for s in part],
                                       [r[3] for r in res], scores=[r[1] for r in res]))
                for s, r in zip(part, res):
                    per_sample[(s["session"], s["utt"])][w].update({m: r[0], f"{m}_p": r[1], f"{m}_thr": r[2]})
    return rows, per_sample


def model_methods(variants) -> list:
    return [method_name(m, v) for v in variants for m in ("Y3", "Y5")]


def render_apply(meta: dict, train: list, test: list, rows: list, per_sample: dict) -> str:
    sessions = sorted({s["session"] for s in test})
    variants = meta.get("variants", ["full"])
    sources = sorted({info.get("threshold_source", "?") for info in meta["models"].values()})
    lines = [f"# {HEADER}", ""]
    if meta.get("note"):
        lines += [f"**{meta['note']}**", ""]
    lines += [f"Model: eğitim oturumları {sorted({s['session'] for s in train})}. Test: {sessions} "
              f"(eğitimde KULLANILMADI), {len({(s['session'], s['utt']) for s in test})} konuşma; etiketler "
              f"{dict(sorted(Counter(s['label'] for s in test if s['window_ms'] == max(x['window_ms'] for x in test)).items()))}.",
              f"Eşikler modelden (Y3/Y5; kaynak {', '.join(sources)}) ve eğitim verisinden (Y2 öğrenilen); "
              "test verisine göre AYARLANMADI.", ""]
    methods = model_methods(variants)
    lines += render_table(rows) + ["", f"## Örnek başına kararlar ve P(interruption) (W{Y4_WINDOW_MS:g})", "",
                                   "| oturum | utt | etiket | tiny metni | Y1 | Y2 öğr. | Y2 600 | Y4 | "
                                   + " | ".join(f"{m} (p)" for m in methods) + " |",
                                   "|---" * (8 + len(methods)) + "|"]
    short = {"INTERRUPT": "KES", "IGNORE": "devam"}
    for (session, utt), d in sorted(per_sample.items()):
        w = d.get(Y4_WINDOW_MS) or d[max(k for k in d if k != "sample")]
        s = d["sample"]
        lines.append(
            f"| {session} | {utt} | {s['label']} | {s.get('asr_text') or '-'} | {short[w['Y1']]} | "
            f"{short[w['Y2 öğrenilen']]} | {short[w['Y2 sabit']]} | {short.get(w.get('Y4'), w.get('Y4', '-'))} | "
            + " | ".join(f"{short[w[m]]} ({w[f'{m}_p']:.2f})" for m in methods) + " |"
        )
    lines += ["", "Tüm pencereler: `<rapor adı>_samples.csv`."]
    return "\n".join(lines) + "\n"


def main_apply(args) -> dict:
    meta, _ = load_meta_checked(args.model_dir)
    train = tc.read_dataset(args.model_dir / "dataset.csv")
    test = tc.read_dataset(args.apply / "dataset.csv")
    overlap = sorted({s["session"] for s in train} & {s["session"] for s in test})
    if overlap:
        raise SystemExit(f"test oturumları eğitimde de var: {overlap} (bu kayıtlar eğitimde kullanılmamalı)")
    fixed = float(SETTINGS.barge_in_min_duration_ms if args.y2_fixed_ms is None else args.y2_fixed_ms)
    judge = make_judge() if args.y4 else None
    variants = meta.get("variants", ["full"])
    rows, per_sample = apply_rows(train, test, args.model_dir, meta["target_catch"], fixed, judge, variants)
    report = render_apply(meta, train, test, rows, per_sample)
    print(report)
    name = f"{Path(args.model_dir).name}__{Path(args.apply).name}"
    path = write_outputs(args.out, name, report, rows)
    write_rows_per_sample(args.out / f"{name}_samples.csv", per_sample, model_methods(variants))
    print(f"rapor: {path}")
    return {"rows": rows, "per_sample": per_sample, "report": report}


def write_rows_per_sample(path: Path, per_sample: dict, methods=("Y3", "Y5")) -> None:
    """Örnek x pencere başına tüm kararlar (hata çözümlemesi için)."""
    out = []
    for (session, utt), entry in sorted(per_sample.items()):
        for w in sorted(k for k in entry if k != "sample"):
            s = entry["sample"]
            out.append({"session": session, "utt": utt, "window_ms": w, "label": s["label"],
                        "asr_text": s.get("asr_text", ""), "voiced_ms": s["voiced_ms"],
                        "energy_max_db": s.get("energy_max_db"), **entry[w]})
    fields = ["session", "utt", "window_ms", "label", "asr_text", "voiced_ms", "energy_max_db", "Y1", "Y2 öğrenilen",
              "Y2 sabit", "Y4", "y4_raw", "y4_response_ms"] + [f"{m}{k}" for m in methods for k in ("", "_p", "_thr")]
    tc.write_rows(path, out, fields)


def load_meta_checked(model_dir: Path) -> tuple:
    """Meta + kod/özellik kontrolü, lightgbm'siz (tree_model)."""
    from modules.tree_model import check_meta, read_meta

    meta = read_meta(model_dir)
    check_meta(meta, model_dir)
    return meta, None


def make_judge():
    from modules.llm_judge import LLMJudge

    return LLMJudge()


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Y1/Y2/Y3/Y5 karşılaştırması (aynı örnekler, LOSO).")
    ap.add_argument("model_dir", type=Path, help="results/models/<ad>")
    ap.add_argument("--out", type=Path, default=COMPARE_DIR)
    ap.add_argument("--y2-fixed-ms", type=float, default=None, help="sabit Y2 eşiği (varsayılan BARGE_IN_MIN_DURATION_MS)")
    ap.add_argument("--y4", action="store_true", help="Y4 dil modeli hakemini de çalıştır (Ollama; önbellekli)")
    ap.add_argument("--apply", type=Path, default=None, metavar="VERI_KLASORU",
                    help="modeli başka oturumların dataset.csv'sinde uygula (train_classifier --dataset-only)")
    args = ap.parse_args(argv)
    if args.apply is not None:
        return main_apply(args)
    meta, _ = tc.load_models(args.model_dir)  # kod/özellik uyuşmazlığında açık hata
    samples = tc.read_dataset(args.model_dir / "dataset.csv")
    oof = ev.read_csv(args.model_dir / "oof.csv")
    print(HEADER)
    tc.warn_banner(meta.get("warnings", []))
    judge = make_judge() if args.y4 else None
    sections, all_rows, y4_details = [], [], []
    for variant in meta.get("variants", ["full"]):
        for subset in meta.get("subsets", ["all"]):
            rows, tests = compare(samples, oof, meta["target_catch"], variant, subset, args.y2_fixed_ms, judge,
                                  y4_details)
            if rows:
                sections.append((variant, subset, rows, tests))
                all_rows.extend(rows)
    if not sections:
        raise SystemExit("Karşılaştırılacak LOSO tahmini yok (en az 2 oturum gerekir).")
    report = render(meta, sections)
    print(report)
    path = write_outputs(args.out, Path(args.model_dir).name, report, all_rows, y4_details)
    print(f"rapor: {path}")
    return {"rows": all_rows, "sections": sections, "report": report}


if __name__ == "__main__":
    main()
