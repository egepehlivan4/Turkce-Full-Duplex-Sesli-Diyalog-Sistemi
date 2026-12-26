"""Son analiz: deney (canlı, katılımcılı) + çevrimdışı (LOSO out-of-fold).

    python tools/final_analysis.py --model-dir results/models/<ad> [--out results/analysis/<ad>]

Hipotezler
- H1 (çevrimdışı): Y3 ile Y5, GERİ BİLDİRİMLERDE yanlış susma; kesin McNemar
  (aynı örnekler, eşleşmiş). Ana test 750 ms penceresi; 300/500 ek bilgi.
  Kaynak: train_classifier oof.csv (variant full, subset all).
- H2 (canlı): katılımcı bazında Y1 ile Y5 yanlış susma oranı, eşleştirilmiş
  Wilcoxon. Geri bildirimi olmayan katılımcı (Y1 ya da Y5 oturumunda) hariç ve
  raporlanır.
- Farklar için bootstrap %95 aralık (yüzdelik): canlıda katılımcı, çevrimdışında
  kaynak (katılımcı kodu; yoksa oturum) yeniden örneklenir; sabit seed.
- Makro F1 (ikili: söz kesme / diğerleri; Y3/Y5 için ayrıca 3 sınıf), PR eğrisi
  altı alan (ortalama kesinlik, söz kesme pozitif), gecikme medyan/%95, kappa.
- Hedef kontrolü (canlı): Y5 yanlış susmada Y1'e göre göreli >= %50 azalma ve
  Y5 söz kesme yakalama >= %85.
Az örnekte "yetersiz veri" yazılır, p değeri anlamlılık olarak sunulmaz.

Canlı oturumlar: results/deney/<kod>/durum.json'da A ve B adımlarının SON
'tamam' denemesi; 'eksik' denemeler analize girmez (sayıları raporlanır).
Örnekler etiketleme aracıyla aynı: onset'te asistan sesi çalıyordu (SPEAK).
Etiketler results/labels/<oturum>_<etiketleyici>.csv ('unclear' dışarıda).

Gizlilik: hata dökümü metin içerir (ilk kelime, bağlam, ASR); katılımcı
oturumu varsa şifreli yazılır (hata_dokumu.csv.enc, kasa: deney klasörü).
Diğer çıktılarda metin yoktur.

Yapay veri: --yapay, 'yapay' ile başlayan etiketleyici, etik bilgisi 'YAPAY'
ile başlayan katılımcı ya da modelde settings.yapay varsa HER çıktı
"YAPAY VERİ" diye işaretlenir.
"""

import argparse
import csv
import io
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate as ev  # noqa: E402
from compare_methods import macro_f1, mcnemar_exact  # noqa: E402
from config import SETTINGS  # noqa: E402

CLASSES = ("backchannel", "interruption", "other")
NON_INTERRUPT = ("backchannel", "other")
METHOD_CODES = {"vad_only": "Y1", "duration": "Y2", "acoustic": "Y3", "context": "Y5", "y3": "Y3", "y5": "Y5"}
MAIN_WINDOW = 750
SEED = 0
N_BOOT = 2000
# "yetersiz veri" sınırları: bunların altında kesin testler bile 0,05'e inemez
# (McNemar: b+c=5 -> en küçük p 0,0625; Wilcoxon: n=5 -> 0,0625) ya da oranlar
# çok oynak.
MIN_DISCORDANT = 6
MIN_PAIRS = 6
SHORT_FRACTION = 0.5  # "erken bitir" ile planın yarısından kısa tamamlanan oturum notlara yazılır
MIN_RATE_N = 10
TARGET_REDUCTION = 0.5
TARGET_CATCH = 0.85
SYNTH_BANNER = "YAPAY VERİ — gerçek katılımcı değildir; sonuçlar yalnızca hattın çalıştığını gösterir"
COLORS = {"base": "#2b9db4", "y5": "#e09a10", "ink": "#0c2b35", "muted": "#4d6a73", "grid": "#e8eef0"}


# --- yardımcılar ---------------------------------------------------------------


def code_of(session: str) -> str | None:
    m = re.match(r"^([KE]\d{2,3})-", session or "")
    return m.group(1) if m else None


def source_of(session: str) -> str:
    """Bootstrap kümesi: katılımcı kodu, yoksa oturum."""
    return code_of(session) or session


def rate(rows: list, label_set, positive: str = "INTERRUPT") -> dict:
    sel = [r for r in rows if r["label"] in label_set and r["decision"] in ("INTERRUPT", "IGNORE")]
    x, n = sum(r["decision"] == positive for r in sel), len(sel)
    lo, hi = ev.wilson(x, n)
    return {"x": x, "n": n, "p": (x / n if n else None), "lo": lo, "hi": hi}


def false_stop(rows: list, labels=("backchannel",)) -> dict:
    """Yanlış susma: geri bildirimde INTERRUPT (H1/H2 tanımı)."""
    return rate(rows, labels)


def catch(rows: list) -> dict:
    return rate(rows, ("interruption",))


def binary_f1(rows: list) -> float | None:
    sel = [r for r in rows if r["decision"] in ("INTERRUPT", "IGNORE")]
    truth = ["int" if r["label"] == "interruption" else "no" for r in sel]
    pred = ["int" if r["decision"] == "INTERRUPT" else "no" for r in sel]
    return macro_f1(truth, pred, ("int", "no"))


def average_precision(scores: list, positive: list) -> tuple:
    """PR eğrisi altı alan (ortalama kesinlik, adım fonksiyonu; sklearn'süz).
    Dönüş (ap ya da None, recall dizisi, precision dizisi)."""
    pairs = [(float(s), bool(p)) for s, p in zip(scores, positive) if s is not None and not math.isnan(float(s))]
    n_pos = sum(p for _, p in pairs)
    if not pairs or n_pos == 0 or n_pos == len(pairs):
        return None, [], []
    pairs.sort(key=lambda t: -t[0])
    s = np.array([v for v, _ in pairs])
    y = np.array([p for _, p in pairs], dtype=float)
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]  # eşit skorlar tek eşik
    recall, precision = tp[last] / n_pos, tp[last] / (tp[last] + fp[last])
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    return ap, [0.0, *recall.tolist()], [1.0, *precision.tolist()]


def latency(values: list) -> dict:
    v = [float(x) for x in values if x is not None]
    return {"n": len(v), "median": (statistics.median(v) if v else None), "p95": ev.percentile(v, 95)}


def bootstrap(clusters: dict, stat, n_boot: int, seed: int) -> tuple:
    """Küme bootstrap'ı: kümeler (kaynak -> satırlar) yerine konarak çekilir;
    stat(satırlar) -> sayı ya da None. Dönüş (alt, üst, geçerli tekrar)."""
    keys = sorted(clusters)
    if len(keys) < 2:
        return None, None, 0
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        v = stat([r for i in pick for r in clusters[keys[i]]])
        if v is not None and not math.isnan(v):
            out.append(v)
    if len(out) < n_boot // 2:
        return None, None, len(out)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), len(out)


# --- H1: çevrimdışı ----------------------------------------------------------------


def load_offline(model_dir: Path) -> tuple:
    """oof.csv -> satırlar (yöntem Y3/Y5) ve meta."""
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8")) if (model_dir / "meta.json").exists() else {}
    rows = []
    for r in ev.read_csv(model_dir / "oof.csv"):
        if r.get("variant", "full") != "full" or r.get("subset", "all") != "all" or r["set"] not in ("y3", "y5"):
            continue
        rows.append(
            {
                "method": METHOD_CODES[r["set"]],
                "session": r["session"],
                "source": source_of(r["session"]),
                "utt": int(r["utt"]),
                "window_ms": int(float(r["window_ms"])),
                "label": r["label"],
                "decision": r["decision"],
                "pred_class": r.get("pred_class"),
                "p_interruption": float(r["p_interruption"]),
                "latency_ms": float(r["window_ms"]) + float(r.get("predict_ms") or 0.0),
            }
        )
    return rows, meta


def h1(offline: list, window: int, n_boot: int, seed: int) -> dict:
    """Y3 ile Y5 aynı geri bildirimlerde: b = Y3 keser & Y5 kesmez, c = tersi."""
    by = defaultdict(dict)
    for r in offline:
        if r["window_ms"] == window and r["label"] == "backchannel":
            by[(r["session"], r["utt"])][r["method"]] = r
    pairs = [(v["Y3"], v["Y5"]) for v in by.values() if "Y3" in v and "Y5" in v]
    b = sum(a["decision"] == "INTERRUPT" and z["decision"] != "INTERRUPT" for a, z in pairs)
    c = sum(a["decision"] != "INTERRUPT" and z["decision"] == "INTERRUPT" for a, z in pairs)
    n = len(pairs)
    clusters = defaultdict(list)
    for a, z in pairs:
        clusters[a["source"]].append((a, z))

    def diff(sample):
        if not sample:
            return None
        return (sum(a["decision"] == "INTERRUPT" for a, _ in sample) - sum(z["decision"] == "INTERRUPT" for _, z in sample)) / len(sample)

    lo, hi, reps = bootstrap(clusters, diff, n_boot, seed)
    enough = n >= MIN_RATE_N and b + c >= MIN_DISCORDANT
    return {
        "window_ms": window,
        "n_pairs": n,
        "n_sources": len(clusters),
        "y3_false_stop": (sum(a["decision"] == "INTERRUPT" for a, _ in pairs) / n if n else None),
        "y5_false_stop": (sum(z["decision"] == "INTERRUPT" for _, z in pairs) / n if n else None),
        "b_y3_only": b,
        "c_y5_only": c,
        "p_mcnemar": mcnemar_exact(b, c),
        "diff": diff(pairs),
        "diff_lo": lo,
        "diff_hi": hi,
        "boot_reps": reps,
        "status": "ok" if enough else "yetersiz veri",
    }


# --- H2: canlı ---------------------------------------------------------------------


def participants(experiment_dir: Path, modes=("katilimci",)) -> list:
    """durum.json'lar -> [{kod, mod, etik, oturumlar: {A: sid|None, B: ...}, eksik: n}]."""
    out = []
    for path in sorted(Path(experiment_dir).glob("*/durum.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("mod") not in modes:
            continue
        sessions, missing, short = {}, 0, []
        for step in ("A", "B"):
            tries = d["adimlar"].get(step, {}).get("denemeler", [])
            missing += sum(t.get("durum") != "tamam" for t in tries)
            done = [t for t in tries if t.get("durum") == "tamam"]
            sessions[step] = done[-1]["oturum"] if done else None
            if done and done[-1].get("sure_s") is not None and done[-1].get("planlanan_s"):
                if done[-1]["sure_s"] < SHORT_FRACTION * done[-1]["planlanan_s"]:
                    short.append(f"{d['kod']} {step}: 'erken bitir' ile {done[-1]['sure_s']:.0f} / "
                                 f"{done[-1]['planlanan_s']:.0f} sn (planın %{100 * SHORT_FRACTION:.0f}'inden kısa)")
        order = d.get("sira") or [None, None]
        out.append({"kod": d["kod"], "mod": d.get("mod"), "etik": d.get("etik_onay") or d.get("etik") or "", "oturumlar": sessions,
                    "yontemler": {"A": order[0], "B": order[1]},
                    "eksik": missing, "dir": path.parent, "kisa": short})
    return out


def _first_word(text: str | None) -> str:
    from modules.context import turkish_lower

    words = re.findall(r"\w+", turkish_lower(text or ""))
    return words[0] if words else ""


def session_rows(stem: Path, labels: dict, planned: str | None = None, notes: list | None = None) -> list:
    """Bir canlı oturumun etiketli SPEAK konuşmaları (karar + hata dökümü bilgisi).
    planned: deney planındaki yöntem (durum.json sırası); yöntem buradan alınır,
    logdaki strateji farklıysa notes'a uyarı yazılır."""
    import replay_session as rs
    from modules.context import context_at

    s = rs.load_session(stem)
    logged = s.start.get("strategy")
    method = METHOD_CODES.get(planned or logged, planned or logged)
    if planned and logged != planned and notes is not None:
        notes.append(f"{s.name}: planlanan yöntem {planned}, logdaki strateji {logged}")
    texts, finals = defaultdict(list), {}
    for e in s.events:
        if e.get("event") == "decision_asr" and e.get("text"):
            texts[e.get("utt")].append((e.get("at_ms") or 0, e["text"]))
        elif e.get("event") == "asr_final" and e.get("utt") is not None:
            finals[e["utt"]] = e.get("text") or ""
    rows = []
    for u in rs.speak_onsets(s.events, s.timeline, s.alignment):
        label = labels.get((s.name, u["utt"]))
        if label not in CLASSES:
            continue
        ctx = context_at(s.timeline.turns, s.timeline.segments, s.alignment.wall(u["onset_ms"]))
        at = max(texts[u["utt"]])[1] if texts[u["utt"]] else ""
        final = finals.get(u["utt"], "")
        rows.append(
            {
                "method": method,
                "session": s.name,
                "source": source_of(s.name),
                "utt": u["utt"],
                "label": label,
                "decision": u["decision"] if u["decision"] in ("INTERRUPT", "IGNORE") else None,
                "latency_ms": u["latency_ms"],
                "voiced_ms": u["voiced_ms"],
                "first_word": _first_word(at or final),
                "text_at_decision": at,
                "text_final": final,
                "ctx_prev": ctx.prev_sentence or "",
                "ctx_current": ctx.current_spoken,
                "ms_since_sentence_start": ctx.ms_since_sentence_start,
            }
        )
    return rows


def load_live(experiment_dir: Path, labels: dict, modes=("katilimci",)) -> tuple:
    people = participants(experiment_dir, modes)
    import replay_session as rs

    rows, notes = [], []
    for p in people:
        notes.extend(p.get("kisa", []))
        for step, sid in p["oturumlar"].items():
            if sid:
                rows.extend(dict(r, step=step) for r in session_rows(p["dir"] / sid, labels, p["yontemler"][step], notes))
                if rs.was_truncated(p["dir"] / sid):
                    notes.append(f"{sid}: şifreli kayıt yarım kalmış (çökme/elektrik); son kısmı analizde yok")
    return rows, people, notes


def h2(live: list, people: list, n_boot: int, seed: int) -> dict:
    per, excluded = [], []
    for p in people:
        mine = [r for r in live if r["source"] == p["kod"]]
        fs = {m: false_stop([r for r in mine if r["method"] == m]) for m in ("Y1", "Y5")}
        if not (p["oturumlar"].get("A") and p["oturumlar"].get("B")):
            excluded.append({"kod": p["kod"], "neden": "tamamlanmış A ve B oturumu yok"})
        elif fs["Y1"]["n"] == 0 or fs["Y5"]["n"] == 0:
            which = ", ".join(m for m in ("Y1", "Y5") if fs[m]["n"] == 0)
            excluded.append({"kod": p["kod"], "neden": f"geri bildirim yok ({which} oturumunda)"})
        else:
            per.append({"kod": p["kod"], "y1": fs["Y1"]["p"], "y5": fs["Y5"]["p"],
                        "n_y1": fs["Y1"]["n"], "n_y5": fs["Y5"]["n"]})
    result = {"n": len(per), "per_participant": per, "excluded": excluded, "p_wilcoxon": None, "statistic": None}
    diffs = [q["y1"] - q["y5"] for q in per]
    if per:
        result["mean_diff"] = float(np.mean(diffs))
        lo, hi, reps = bootstrap({q["kod"]: [q] for q in per},
                                 lambda s: float(np.mean([q["y1"] - q["y5"] for q in s])) if s else None, n_boot, seed)
        result.update(diff_lo=lo, diff_hi=hi, boot_reps=reps)
    nz = sum(d != 0 for d in diffs)  # zero_method="wilcox" sıfır farkları atar: etkin n
    result["n_nonzero"] = nz
    if nz >= MIN_PAIRS:
        from scipy.stats import wilcoxon

        w = wilcoxon([q["y1"] for q in per], [q["y5"] for q in per], zero_method="wilcox", alternative="two-sided")
        result.update(p_wilcoxon=float(w.pvalue), statistic=float(w.statistic))
    result["status"] = "ok" if nz >= MIN_PAIRS else "yetersiz veri"
    return result


# --- tablolar -------------------------------------------------------------------------


def method_table(rows: list, scope: str, window=None) -> list:
    out = []
    for m in sorted({r["method"] for r in rows}):
        mine = [r for r in rows if r["method"] == m]
        fs_all, c = false_stop(mine, NON_INTERRUPT), catch(mine)
        fs_bc = false_stop(mine)
        ap = None
        if mine and "p_interruption" in mine[0]:
            ap, _, _ = average_precision([r["p_interruption"] for r in mine], [r["label"] == "interruption" for r in mine])
        f1_3 = None
        if mine and mine[0].get("pred_class"):
            f1_3 = macro_f1([r["label"] for r in mine], [r["pred_class"] for r in mine], CLASSES)
        lat = latency([r["latency_ms"] for r in mine if r["decision"]])
        out.append(
            {
                "kapsam": scope,
                "pencere_ms": window if window is not None else "",
                "yontem": m,
                "n": len(mine),
                "kararsiz": sum(r["decision"] is None for r in mine),
                "yanlis_susma_gb_x": fs_bc["x"], "yanlis_susma_gb_n": fs_bc["n"], "yanlis_susma_gb": fs_bc["p"],
                "yanlis_susma_gb_lo": fs_bc["lo"], "yanlis_susma_gb_hi": fs_bc["hi"],
                "yanlis_susma_tum_x": fs_all["x"], "yanlis_susma_tum_n": fs_all["n"], "yanlis_susma_tum": fs_all["p"],
                "yakalama_x": c["x"], "yakalama_n": c["n"], "yakalama": c["p"], "yakalama_lo": c["lo"], "yakalama_hi": c["hi"],
                "makro_f1_ikili": binary_f1(mine),
                "makro_f1_3sinif": f1_3,
                "pr_auc": ap,
                "gecikme_medyan_ms": lat["median"],
                "gecikme_p95_ms": lat["p95"],
            }
        )
    return out


def target_check(live: list) -> dict:
    y1, y5 = false_stop([r for r in live if r["method"] == "Y1"]), false_stop([r for r in live if r["method"] == "Y5"])
    c5 = catch([r for r in live if r["method"] == "Y5"])
    out = {"y1_false_stop": y1, "y5_false_stop": y5, "y5_catch": c5, "reduction": None}
    if y1["p"]:
        out["reduction"] = (y1["p"] - y5["p"]) / y1["p"] if y5["p"] is not None else None
    enough_fs = min(y1["n"], y5["n"]) >= MIN_RATE_N
    out["reduction_status"] = ("yetersiz veri" if not enough_fs or out["reduction"] is None
                               else "sağlandı" if out["reduction"] >= TARGET_REDUCTION else "sağlanmadı")
    out["catch_status"] = ("yetersiz veri" if c5["n"] < MIN_RATE_N
                           else "sağlandı" if c5["p"] >= TARGET_CATCH else "sağlanmadı")
    return out


def error_rows(live: list, offline: list, window: int) -> list:
    """Yanlış kararlar: yanlış susma (geri bildirim/diğer + INTERRUPT) ve kaçırılan söz kesme."""
    text = {(r["session"], r["utt"]): r for r in live}
    out = []
    for kind, rows in (("canli", live), ("cevrimdisi", [r for r in offline if r["window_ms"] == window])):
        for r in rows:
            if r["decision"] is None:
                continue
            wrong = (r["label"] in NON_INTERRUPT and r["decision"] == "INTERRUPT") or (
                r["label"] == "interruption" and r["decision"] == "IGNORE")
            if not wrong:
                continue
            t = text.get((r["session"], r["utt"]), {})
            at, final = t.get("text_at_decision", ""), t.get("text_final", "")
            out.append(
                {
                    "kapsam": kind,
                    "yontem": r["method"],
                    "pencere_ms": window if kind == "cevrimdisi" else "",
                    "kaynak": r["source"],
                    "oturum": r["session"],
                    "utt": r["utt"],
                    "sinif": r["label"],
                    "karar": r["decision"],
                    "hata": "yanlis_susma" if r["decision"] == "INTERRUPT" else "kacirilan_soz_kesme",
                    "ilk_kelime": t.get("first_word", ""),
                    "sure_ms": t.get("voiced_ms", ""),
                    "cumle_basindan_ms": t.get("ms_since_sentence_start", ""),
                    "baglam_onceki": t.get("ctx_prev", ""),
                    "baglam_cumle": t.get("ctx_current", ""),
                    "karar_ani_asr": at,
                    "final_asr": final,
                    # Referans döküm yok: ASR hatası yaklaşık, karar anı metni (tiny) ile final (small) farkı.
                    "asr_farki": ("metin yok" if not (at or final) else "karar anında metin yok" if not at
                                  else "farklı" if _first_word(at) != _first_word(final) else "aynı ilk kelime"),
                }
            )
    return out


def error_summary(errors: list) -> list:
    """Metinsiz özet (şifresiz yazılabilir): yöntem x hata x sınıf, ASR farkı, süre aralığı."""
    def bucket(ms):
        if ms in ("", None):
            return "bilinmiyor"
        ms = float(ms)
        return "<300" if ms < 300 else "300-750" if ms < 750 else ">=750"

    c = Counter((e["kapsam"], e["yontem"], e["hata"], e["sinif"], e["asr_farki"], bucket(e["sure_ms"])) for e in errors)
    return [{"kapsam": k[0], "yontem": k[1], "hata": k[2], "sinif": k[3], "asr_farki": k[4], "sure": k[5], "adet": n}
            for k, n in sorted(c.items())]


# --- çıktılar --------------------------------------------------------------------------


def _csv_bytes(rows: list, fields: list, synthetic: bool) -> bytes:
    buf = io.StringIO()
    if synthetic:
        fields = ["yapay_veri", *fields]
        rows = [dict(r, yapay_veri="EVET") for r in rows]
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    return buf.getvalue().encode("utf-8")


def write_csv(path: Path, rows: list, fields: list, synthetic: bool) -> None:
    path.write_bytes(_csv_bytes(rows, fields, synthetic))


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": COLORS["muted"], "axes.labelcolor": COLORS["ink"],
                         "xtick.color": COLORS["ink"], "ytick.color": COLORS["ink"], "axes.spines.top": False,
                         "axes.spines.right": False})
    return plt


def _finish(fig, ax, path: Path, title: str, synthetic: bool) -> None:
    ax.set_title(("YAPAY VERİ — " if synthetic else "") + title, loc="left", fontsize=10, color=COLORS["ink"])
    if synthetic:
        fig.text(0.99, 0.01, "YAPAY VERİ", ha="right", va="bottom", fontsize=8, color=COLORS["muted"])
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    import matplotlib.pyplot as plt

    plt.close(fig)


def plot_rates(path: Path, table: list, title: str, synthetic: bool) -> None:
    """Yanlış susma (geri bildirim) ve yakalama; Wilson aralığı, değer etiketli."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    metrics = (("yanlis_susma_gb", "Yanlış susma\n(geri bildirim)"), ("yakalama", "Söz kesme\nyakalama"))
    width = 0.8 / max(1, len(table))
    for i, row in enumerate(table):
        color = COLORS["y5"] if row["yontem"] == "Y5" else COLORS["base"]
        labeled = False
        for j, (key, _) in enumerate(metrics):
            p = row[key]
            if p is None:
                continue
            x = j + (i - (len(table) - 1) / 2) * width
            lo, hi = row[f"{key}_lo"], row[f"{key}_hi"]
            ax.bar(x, p, width * 0.92, color=color, label=None if labeled else row["yontem"])
            labeled = True
            ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], color=COLORS["ink"], linewidth=1, capsize=2)
            n = row[f"{key}_n"]
            ax.text(x, hi + 0.03, f"%{p * 100:.0f}\nn={n}", ha="center", va="bottom", fontsize=7, color=COLORS["ink"])
    ax.set_xticks(range(len(metrics)), [m[1] for m in metrics])
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.set_ylabel("%")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(table))  # başlık satırında, çubuk etiketlerinden uzak
    _finish(fig, ax, path, title, synthetic)


def plot_participants(path: Path, res: dict, synthetic: bool) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    per = res["per_participant"]
    # Aynı değerdeki katılımcılar üst üste binmesin: sabit (rastgele olmayan) yatay kaydırma.
    off = [(i - (len(per) - 1) / 2) * min(0.04, 0.3 / max(1, len(per))) for i in range(len(per))]
    for q, d in zip(per, off):
        ax.plot([0 + d, 1 + d], [q["y1"], q["y5"]], color=COLORS["muted"], linewidth=1, alpha=0.7)
    ax.scatter([d for d in off], [q["y1"] for q in per], s=28, color=COLORS["base"], zorder=3, edgecolor="white", linewidth=1)
    ax.scatter([1 + d for d in off], [q["y5"] for q in per], s=28, color=COLORS["y5"], zorder=3, edgecolor="white", linewidth=1)
    for x, key in ((0, "y1"), (1, "y5")):
        if per:
            ax.text(x, 1.04, f"ort. {np.mean([q[key] for q in per]):.2f}", ha="center", va="bottom", fontsize=8, color=COLORS["ink"])
    ax.set_xticks([0, 1], ["Y1 Yalnızca VAD", "Y5 Bağlam dahil"])
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylim(-0.05, 1.15)
    ax.set_ylabel("Yanlış susma oranı (geri bildirim)")
    _finish(fig, ax, path, f"H2: katılımcı başına (n={res['n']})", synthetic)


def plot_pr(path: Path, offline: list, window: int, synthetic: bool) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for m, color in (("Y3", COLORS["base"]), ("Y5", COLORS["y5"])):
        mine = [r for r in offline if r["method"] == m and r["window_ms"] == window]
        ap, rec, prec = average_precision([r["p_interruption"] for r in mine], [r["label"] == "interruption" for r in mine])
        if ap is None:
            continue
        ax.step(rec, prec, where="post", color=color, linewidth=2, label=f"{m} (alan {ap:.2f}, n={len(mine)})")
    ax.legend(frameon=False, loc="lower left")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Yakalama (recall)")
    ax.set_ylabel("Kesinlik (precision)")
    _finish(fig, ax, path, f"Söz kesme PR eğrisi, {window} ms (çevrimdışı)", synthetic)


def plot_latency(path: Path, live: list, synthetic: bool) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    data, names, colors = [], [], []
    for m in ("Y1", "Y5"):
        v = [r["latency_ms"] for r in live if r["method"] == m and r["decision"] and r["latency_ms"] is not None]
        if v:
            data.append(v)
            names.append(f"{m} (n={len(v)})")
            colors.append(COLORS["y5"] if m == "Y5" else COLORS["base"])
    if data:
        bp = ax.boxplot(data, patch_artist=True, widths=0.45, medianprops={"color": COLORS["ink"]})
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_edgecolor(c)
        ax.set_xticks(range(1, len(names) + 1), names)
    ax.set_ylabel("Karar gecikmesi (ms, onset'ten)")
    _finish(fig, ax, path, "Canlı karar gecikmesi", synthetic)


def _pct(p) -> str:
    return "–" if p is None else f"%{p * 100:.1f}"


def _rate_text(x, n, lo, hi) -> str:
    if not n:
        return "– (n=0)"
    return f"{x}/{n} = %{x / n * 100:.1f} [%{lo * 100:.1f}, %{hi * 100:.1f}]"


def _num(v, fmt: str = "{:.2f}") -> str:
    return "–" if v is None else fmt.format(v)


def _p(p, status) -> str:
    if status != "ok" or p is None:
        return "yetersiz veri (anlamlılık iddia edilmez)"
    return f"{p:.4f}"


def summary_md(res: dict) -> str:
    L = []
    if res["synthetic"]:
        L += [f"> **{SYNTH_BANNER}**", ""]
    L += ["# Son analiz", "", f"Oluşturma: {res['created']} · seed {res['seed']} · bootstrap {res['n_boot']} tekrar", ""]
    if res.get("model_note"):
        L += [f"> Model notu: {res['model_note']}", ""]
    L += ["## Veri", ""]
    L += [f"- Canlı: {res['n_participants']} katılımcı, {res['n_live']} etiketli SPEAK konuşması; "
          f"eksik (analize girmeyen) deneme: {res['n_incomplete']}"]
    L += [f"- Çevrimdışı: {res['n_offline_sessions']} oturum (model: `{res['model_dir']}`)"
          + (" — oof.csv boş: LOSO en az 2 oturum ister" if not res["n_offline_sessions"] else "")]
    L += [f"- Uyarı: {w}" for w in res.get("model_warnings") or []]
    L += [f"- Etiketleyiciler arası uyum (Cohen kappa): " + ("; ".join(
        f"{a}–{b}: {'–' if k is None else f'{k:.2f}'} (n={n})" for a, b, n, k in res["kappa"]) or "tek etiketleyici, hesaplanmadı"), ""]

    r1 = res["h1"]
    L += ["## H1 — Y3 ile Y5, geri bildirimlerde yanlış susma (çevrimdışı, kesin McNemar)", ""]
    L += [f"Ana test {r1['window_ms']} ms: {r1['n_pairs']} eşleşmiş geri bildirim, {r1['n_sources']} kaynak.",
          f"Y3 yanlış susma {_pct(r1['y3_false_stop'])}, Y5 {_pct(r1['y5_false_stop'])}; "
          f"yalnız Y3 keser {r1['b_y3_only']}, yalnız Y5 keser {r1['c_y5_only']}.",
          f"Fark (Y3−Y5) {_pct(r1['diff'])}, bootstrap %95 [{_pct(r1['diff_lo'])}, {_pct(r1['diff_hi'])}] (kaynak bazında).",
          f"McNemar p: {_p(r1['p_mcnemar'], r1['status'])}", ""]
    for w, r in sorted(res["h1_other"].items()):
        L += [f"- Ek {w} ms: n={r['n_pairs']}, b={r['b_y3_only']}, c={r['c_y5_only']}, p: {_p(r['p_mcnemar'], r['status'])}"]
    L += [""]

    r2 = res["h2"]
    L += ["## H2 — Y1 ile Y5, katılımcı bazında yanlış susma (canlı, Wilcoxon)", ""]
    L += [f"Dahil {r2['n']} katılımcı."]
    if r2.get("mean_diff") is not None:
        L += [f"Ortalama fark (Y1−Y5) {_pct(r2['mean_diff'])}, bootstrap %95 [{_pct(r2.get('diff_lo'))}, "
              f"{_pct(r2.get('diff_hi'))}] (katılımcı bazında)."]
    L += [f"Wilcoxon p: {_p(r2['p_wilcoxon'], r2['status'])}", ""]
    if r2["excluded"]:
        L += ["Hariç tutulan katılımcılar:", ""] + [f"- {e['kod']}: {e['neden']}" for e in r2["excluded"]] + [""]

    t = res["target"]
    L += ["## Hedef kontrolü (canlı)", ""]
    L += [f"- Yanlış susmada göreli azalma >= %50: Y1 {_pct(t['y1_false_stop']['p'])} -> Y5 {_pct(t['y5_false_stop']['p'])}, "
          f"azalma {_pct(t['reduction'])} — **{t['reduction_status']}**",
          f"- Y5 söz kesme yakalama >= %85: {_rate_text(t['y5_catch']['x'], t['y5_catch']['n'], t['y5_catch']['lo'] or 0, t['y5_catch']['hi'] or 0)} — **{t['catch_status']}**", ""]

    L += ["## Yöntem tablosu", "", "| Kapsam | Pencere | Yöntem | Yanlış susma (gb) | Yakalama | Makro F1 | PR alanı | Gecikme medyan / %95 |",
          "|---|---|---|---|---|---|---|---|"]
    for r in res["table"]:
        L.append(f"| {r['kapsam']} | {r['pencere_ms'] or '–'} | {r['yontem']} | "
                 f"{_rate_text(r['yanlis_susma_gb_x'], r['yanlis_susma_gb_n'], r['yanlis_susma_gb_lo'] or 0, r['yanlis_susma_gb_hi'] or 0)} | "
                 f"{_rate_text(r['yakalama_x'], r['yakalama_n'], r['yakalama_lo'] or 0, r['yakalama_hi'] or 0)} | "
                 f"{_num(r['makro_f1_ikili'])} | {_num(r['pr_auc'])} | "
                 f"{_num(r['gecikme_medyan_ms'], '{:.0f}')} / {_num(r['gecikme_p95_ms'], '{:.0f}')} ms |")
    L += ["", "Makro F1 ikili (söz kesme / diğerleri). Çevrimdışı gecikme: pencere + tahmin süresi (ses akışı), canlı değil.", ""]

    L += ["## Hata dökümü (özet, metinsiz)", ""]
    if res["errors_summary"]:
        L += ["| Kapsam | Yöntem | Hata | Sınıf | ASR farkı | Süre | Adet |", "|---|---|---|---|---|---|---|"]
        L += [f"| {e['kapsam']} | {e['yontem']} | {e['hata']} | {e['sinif']} | {e['asr_farki']} | {e['sure']} | {e['adet']} |"
              for e in res["errors_summary"]]
    else:
        L += ["Yanlış karar yok."]
    L += ["", f"Ayrıntılı döküm (ilk kelime, bağlam, ASR): `{res['errors_file']}`"
          + (" — şifreli; tools/... ile değil, `python -m modules.secure_store <dosya>` ile açılır." if res["errors_file"].endswith(".enc") else ""),
          "ASR farkı yaklaşıktır: referans döküm yok; karar anı metni (tiny) ile final metin (small) karşılaştırılır.", ""]
    L += ["## Notlar", "",
          f"- 'Yetersiz veri' sınırları: McNemar uyuşmayan çift < {MIN_DISCORDANT}, Wilcoxon katılımcı < {MIN_PAIRS}, "
          f"oran n < {MIN_RATE_N}. Bu durumlarda p değeri anlamlılık olarak yorumlanmaz.",
          "- Eksik (yarıda kalan) deneme analize girmez; aynı adımın son 'tamam' denemesi kullanılır.",
          "- THINKING'de başlayan konuşmalar (asistan sesi başlamadan) analiz dışıdır.", ""]
    return "\n".join(L)


# --- ana akış --------------------------------------------------------------------------


def analyze(live: list, people: list, offline: list, labels_raw: dict, *, window: int = MAIN_WINDOW,
            n_boot: int = N_BOOT, seed: int = SEED, synthetic: bool = False, model_dir="", model_note=None, model_warnings=()) -> dict:
    windows = sorted({r["window_ms"] for r in offline})
    table = method_table(live, "canlı")
    for w in windows:
        table += method_table([r for r in offline if r["window_ms"] == w], "çevrimdışı", w)
    h2_res = h2(live, people, n_boot, seed)
    errors = error_rows(live, offline, window)
    import time

    return {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "synthetic": synthetic,
        "seed": seed,
        "n_boot": n_boot,
        "model_dir": str(model_dir),
        "model_note": model_note,
        "model_warnings": list(model_warnings),
        "n_participants": len(people),
        "n_incomplete": sum(p["eksik"] for p in people),
        "n_live": len(live),
        "n_offline_sessions": len({r["session"] for r in offline}),
        "kappa": ev.kappas(labels_raw),
        "h1": h1(offline, window, n_boot, seed),
        "h1_other": {w: h1(offline, w, n_boot, seed) for w in windows if w != window},
        "h2": h2_res,
        "target": target_check(live),
        "table": table,
        "errors": errors,
        "errors_summary": error_summary(errors),
        "errors_file": "",
    }


def write_outputs(res: dict, live: list, offline: list, out_dir: Path, vault=None, window: int = MAIN_WINDOW) -> list:
    """CSV + 300 dpi PNG + Markdown. Metinli hata dökümü katılımcı verisi
    içeriyorsa şifreli (vault gerekir)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    syn = res["synthetic"]
    written = []

    def csv_out(name, rows, fields):
        write_csv(out_dir / name, rows, fields, syn)
        written.append(out_dir / name)

    csv_out("yontemler.csv", res["table"], list(res["table"][0]) if res["table"] else ["kapsam"])
    csv_out("h2_katilimci.csv", res["h2"]["per_participant"], ["kod", "y1", "y5", "n_y1", "n_y5"])
    csv_out("h2_haric.csv", res["h2"]["excluded"], ["kod", "neden"])
    hyp = [{"hipotez": "H1", "pencere_ms": r["window_ms"], "n": r["n_pairs"], "b": r["b_y3_only"], "c": r["c_y5_only"],
            "p": r["p_mcnemar"], "fark": r["diff"], "fark_lo": r["diff_lo"], "fark_hi": r["diff_hi"], "durum": r["status"]}
           for r in [res["h1"], *res["h1_other"].values()]]
    r2 = res["h2"]
    hyp.append({"hipotez": "H2", "pencere_ms": "", "n": r2["n"], "b": "", "c": "", "p": r2["p_wilcoxon"],
                "fark": r2.get("mean_diff"), "fark_lo": r2.get("diff_lo"), "fark_hi": r2.get("diff_hi"), "durum": r2["status"]})
    csv_out("hipotezler.csv", hyp, list(hyp[0]))
    t = res["target"]
    csv_out("hedef.csv", [{"olcut": "yanlis_susma_goreli_azalma", "deger": t["reduction"], "hedef": TARGET_REDUCTION, "durum": t["reduction_status"]},
                          {"olcut": "y5_yakalama", "deger": t["y5_catch"]["p"], "hedef": TARGET_CATCH, "durum": t["catch_status"]}],
            ["olcut", "deger", "hedef", "durum"])
    csv_out("hata_ozeti.csv", res["errors_summary"], ["kapsam", "yontem", "hata", "sinif", "asr_farki", "sure", "adet"])

    fields = list(res["errors"][0]) if res["errors"] else ["kapsam"]
    data = _csv_bytes(res["errors"], fields, syn)
    if any(code_of(e["oturum"]) for e in res["errors"]):
        if vault is None:
            raise RuntimeError("hata dökümü katılımcı metni içeriyor; şifreli yazmak için kasa açık olmalı")
        path = out_dir / "hata_dokumu.csv.enc"
        vault.write_bytes_atomic(path, data)
    else:
        path = out_dir / "hata_dokumu.csv"
        path.write_bytes(data)
    res["errors_file"] = path.name
    written.append(path)

    live_table = [r for r in res["table"] if r["kapsam"] == "canlı"]
    off_table = [r for r in res["table"] if r["kapsam"] == "çevrimdışı" and r["pencere_ms"] == window]
    figs = [("canli_oranlar.png", lambda p: plot_rates(p, live_table, "Canlı: Y1 ve Y5", syn), live_table),
            ("cevrimdisi_oranlar.png", lambda p: plot_rates(p, off_table, f"Çevrimdışı {window} ms: Y3 ve Y5", syn), off_table),
            ("h2_katilimci.png", lambda p: plot_participants(p, res["h2"], syn), res["h2"]["per_participant"]),
            ("pr_egrisi.png", lambda p: plot_pr(p, offline, window, syn), offline),
            ("gecikme.png", lambda p: plot_latency(p, live, syn), live)]
    for name, draw, data_rows in figs:
        if data_rows:
            draw(out_dir / name)
            written.append(out_dir / name)
    (out_dir / "ozet.md").write_text(summary_md(res), encoding="utf-8")
    written.append(out_dir / "ozet.md")
    meta = {k: v for k, v in res.items() if k not in ("errors", "table", "errors_summary")}
    (out_dir / "sonuc.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    written.append(out_dir / "sonuc.json")
    return written


def is_synthetic(flag: bool, labels_raw: dict, people: list, meta: dict) -> bool:
    labelers = {name for by in labels_raw.values() for name in by}
    return bool(flag or any(n.lower().startswith("yapay") for n in labelers)
                or any(p["etik"].upper().startswith("YAPAY") for p in people)
                or (meta.get("settings") or {}).get("yapay"))


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="H1/H2, bootstrap, hedef kontrolü, hata dökümü (CSV + PNG + Markdown).")
    ap.add_argument("--model-dir", type=Path, required=True, help="train_classifier çıktısı (oof.csv, çevrimdışı H1)")
    ap.add_argument("--labels-dir", type=Path, default=SETTINGS.base_dir / "results" / "labels")
    ap.add_argument("--labeler", default=None, help="tek etiketleyici (yoksa uyuşan etiketler)")
    ap.add_argument("--deney-klasoru", type=Path, default=SETTINGS.experiment_dir)
    ap.add_argument("--mod", choices=("katilimci", "ekip", "hepsi"), default="katilimci")
    ap.add_argument("--out", type=Path, default=None, help="varsayılan results/analysis/<model adı>")
    ap.add_argument("--window", type=int, default=MAIN_WINDOW)
    ap.add_argument("--bootstrap", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--yapay", action="store_true", help="çıktıları YAPAY VERİ diye işaretle")
    args = ap.parse_args(argv)

    files = sorted(Path(args.labels_dir).glob("*.csv"))
    labels_raw = ev.load_labels(files)
    labels, disagree = ev.resolve_labels(labels_raw, args.labeler)
    if disagree:
        print(f"UYARI: {disagree} örnekte etiketleyiciler uyuşmuyor; bunlar atlandı")
    modes = ("katilimci", "ekip") if args.mod == "hepsi" else (args.mod,)
    offline, meta = load_offline(args.model_dir)
    vault = None
    if any(Path(args.deney_klasoru).glob("*/durum.json")):
        from modules import secure_store as ss

        vault = ss.unlock(Path(args.deney_klasoru))
    live, people, notes = load_live(args.deney_klasoru, labels, modes)
    for n in notes:
        print(f"UYARI: {n}")
    synthetic = is_synthetic(args.yapay, labels_raw, people, meta)
    res = analyze(live, people, offline, labels_raw, window=args.window, n_boot=args.bootstrap, seed=args.seed,
                  synthetic=synthetic, model_dir=args.model_dir, model_note=meta.get("note"), model_warnings=[*(meta.get("warnings") or ()), *notes])
    out = args.out or SETTINGS.base_dir / "results" / "analysis" / Path(args.model_dir).name
    written = write_outputs(res, live, offline, out, vault, args.window)
    if synthetic:
        print(SYNTH_BANNER)
    print(f"H1 ({args.window} ms): b={res['h1']['b_y3_only']} c={res['h1']['c_y5_only']} -> {res['h1']['status']}")
    print(f"H2: {res['h2']['n']} katılımcı -> {res['h2']['status']}; hariç {len(res['h2']['excluded'])}")
    print(f"çıktı: {out} ({len(written)} dosya)")
    return res


if __name__ == "__main__":
    main()
