"""
Etiketler (tools/label_session.py) + tekrar sonuçları (tools/replay_session.py)
-> strateji/ayar başına metrikler.

- Yanlış susma oranı: geri bildirimde INTERRUPT / karar verilen geri bildirimler
- Söz kesme yakalama oranı: söz kesmede INTERRUPT / karar verilen söz kesmeler
- "Diğer" seslerde susma: diğerde INTERRUPT / karar verilen diğerler
- Karar gecikmesi medyan ve %95 (en yakın sıra), iki sütun: replay gecikmesi
  (onset'ten kesim anına; kesim anı, ana döngü gecikmesi hariç; karar
  verilen etiketli örnekler) ve canlı decision_latency_ms (ana döngü
  gecikmesi dahil; yalnızca canlıda aynı stratejiyle kaydedilmiş oturumlar).
  Raporda canlı gecikme kullanılır.
Her oran "x/n" ve %95 Wilson aralığıyla. Belirsiz etiketler hariç. Karar
verilmeyen örnekler (asistan kendiliğinden sustu) oranlara girmez, ayrı
sayılır. Sonuç truncated örnekli (tümü) ve truncated hariç iki satırda.

Birden fazla etiketleyici: --labeler verilmezse yalnızca tüm etiketleyicilerin
AYNI etiketi verdiği örnekler kullanılır (uyuşmayanlar sayılır); iki
etiketleyici için Cohen kappa (belirsiz de bir kategori).

Çalıştırma:
    python tools/evaluate.py                          # results/labels, results/replay
    python tools/evaluate.py --labeler ege
    python tools/evaluate.py --labels results/labels/20261225_171548_*.csv \\
        --replay results/replay/20261225_171548__*.csv
"""

import argparse
import csv
import glob
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SETTINGS

LABELS_DIR = SETTINGS.base_dir / "results" / "labels"
REPLAY_DIR = SETTINGS.base_dir / "results" / "replay"
EVAL_DIR = SETTINGS.base_dir / "results" / "eval"
CONFIG_KEYS = ("strategy", "model", "applied_window_ms", "lead_ms", "asr_at_ms", "min_duration_ms", "asr_source")
RATES = (
    ("false_stop", "backchannel", "yanlış susma (geri bildirimde kesti)"),
    ("catch", "interruption", "söz kesme yakalama"),
    ("other_stop", "other", "diğer seste susma"),
)


def wilson(x: int, n: int, z: float = 1.96) -> tuple:
    """%95 Wilson aralığı (n=0 -> (None, None))."""
    if n == 0:
        return None, None
    p = x / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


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


def percentile(values: list, q: float):
    """En yakın sıra yöntemi (modules/controller.py oturum özetiyle aynı)."""
    ordered = sorted(v for v in values if v is not None)
    if not ordered:
        return None
    return ordered[max(1, math.ceil(q / 100.0 * len(ordered))) - 1]


def cohen_kappa(a: list, b: list):
    """İki etiket dizisi (aynı örnekler) için Cohen kappa; n=0 -> None."""
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1 - expected)


def _expand(patterns: list) -> list:
    files = []
    for pattern in patterns:
        matched = sorted(glob.glob(str(pattern)))
        files.extend(matched if matched else ([pattern] if Path(pattern).exists() else []))
    return sorted(set(Path(f) for f in files))


def read_csv(path: Path) -> list:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_labels(files: list) -> dict:
    """(session, utt) -> {labeler: label}."""
    labels = defaultdict(dict)
    for path in files:
        for row in read_csv(path):
            labels[(row["session"], int(row["utt"]))][row["labeler"]] = row["label"]
    return labels


def resolve_labels(labels: dict, labeler: str | None) -> tuple:
    """Örnek başına tek etiket. Dönüş: (etiketler, uyuşmayan sayısı)."""
    resolved, disagreements = {}, 0
    for key, by_labeler in labels.items():
        if labeler is not None:
            if labeler in by_labeler:
                resolved[key] = by_labeler[labeler]
            continue
        values = set(by_labeler.values())
        if len(values) == 1:
            resolved[key] = values.pop()
        else:
            disagreements += 1
    return resolved, disagreements


def kappas(labels: dict) -> list:
    """Etiketleyici çiftleri için [(a, b, n, kappa)]."""
    labelers = sorted({name for by in labels.values() for name in by})
    out = []
    for a, b in combinations(labelers, 2):
        common = sorted(k for k, by in labels.items() if a in by and b in by)
        out.append((a, b, len(common), cohen_kappa([labels[k][a] for k in common], [labels[k][b] for k in common])))
    return out


def _bool(value) -> bool:
    return str(value).strip().lower() in ("true", "1")


def _float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _y2_reach(config: tuple, rows: list) -> dict:
    """Y2 (duration): pencerede ulaşılabilecek en büyük voiced_ms = kesim -
    onset = max(W - lead, SPEECH_START - onset). Eşik bundan büyükse strateji o
    pencerede hiç INTERRUPT veremez ("eşik ulaşılamaz")."""
    cfg = dict(zip(CONFIG_KEYS, config))
    if cfg["strategy"] != "duration":
        return {"y2_threshold_reachable": None, "y2_max_voiced_ms": None}
    window, lead, threshold = _float(cfg["applied_window_ms"]), _float(cfg["lead_ms"]), _float(cfg["min_duration_ms"])
    reach = [window - lead] if window is not None and lead is not None else []
    for r in rows:
        start, onset = _float(r.get("start_ms")), _float(r.get("onset_ms"))
        if start is not None and onset is not None:
            reach.append(start - onset)
    if not reach or threshold is None:
        return {"y2_threshold_reachable": None, "y2_max_voiced_ms": None}
    return {"y2_threshold_reachable": threshold <= max(reach) + 1e-6, "y2_max_voiced_ms": round(max(reach), 1)}


def evaluate(replay_rows: list, labels: dict) -> list:
    """Ayar başına [tümü, truncated hariç] metrik satırları."""
    groups = defaultdict(list)
    sessions_by_config = defaultdict(set)  # ayar -> tekrar edilen oturumlar
    rows_by_config = defaultdict(list)
    flagged_by_config = defaultdict(dict)  # ayar -> {oturum: replay uyarıları}
    seen_by_config = defaultdict(set)  # ayar -> SPEAK satırı olan (oturum, canlı utt)
    for row in replay_rows:
        config = tuple(row.get(k, "") for k in CONFIG_KEYS)  # eski CSV: model sütunu yok
        sessions_by_config[config].add(row["session"])
        rows_by_config[config].append(row)
        if row.get("session_warnings"):  # eski replay CSV'lerinde sütun yok
            flagged_by_config[config][row["session"]] = row["session_warnings"]
        if row.get("phase") != "speak" or not row.get("live_utt"):
            continue
        key = (row["session"], int(float(row["live_utt"])))
        seen_by_config[config].add(key)
        label = labels.get(key)
        if label is None or label == "unclear":
            continue
        groups[config].append((row, label))
    for config in sessions_by_config:
        groups.setdefault(config, [])

    results = []
    for config in sorted(groups, key=lambda c: tuple(str(x) for x in c)):
        items = groups[config]
        for subset in ("all", "no_truncated"):
            chosen = [(r, lab) for r, lab in items if subset == "all" or not _bool(r["truncated"])]
            decided = [(r, lab) for r, lab in chosen if r["outcome"] == "decision"]
            out = dict(zip(CONFIG_KEYS, config))
            out.update(_y2_reach(config, rows_by_config[config]))
            # Etiketli (belirsiz hariç) ama bu ayarın tekrarında SPEAK satırı
            # olmayan örnekler (VAD farkı, eşleşmeyen onset, faz farkı).
            missing = sorted(
                k for k, lab in labels.items()
                if lab != "unclear" and k[0] in sessions_by_config[config] and k not in seen_by_config[config]
            )
            out.update(
                subset=subset,
                flagged_sessions=";".join(f"{s}({w})" for s, w in sorted(flagged_by_config[config].items())),
                n_labels_missing=len(missing),
                labels_missing=";".join(f"{s}:{u}" for s, u in missing),
                n_labeled=len(chosen),
                n_decided=len(decided),
                n_undecided=len(chosen) - len(decided),
                n_truncated=sum(_bool(r["truncated"]) for r, _ in chosen),
            )
            for name, label, _ in RATES:
                n = sum(lab == label for _, lab in decided)
                x = sum(lab == label and r["decision"] == "INTERRUPT" for r, lab in decided)
                lo, hi = wilson(x, n)
                out.update({f"{name}_x": x, f"{name}_n": n, f"{name}_rate": x / n if n else None,
                            f"{name}_ci_low": lo, f"{name}_ci_high": hi})
            latencies = [float(r["decision_latency_ms"]) for r, _ in decided if r["decision_latency_ms"] not in ("", None)]
            out.update(
                latency_n=len(latencies),
                latency_median_ms=percentile(latencies, 50),
                latency_p95_ms=percentile(latencies, 95),
            )
            # Raporlanacak gecikme: canlı decision_latency_ms (ana döngü
            # gecikmesi dahil); yalnızca canlıda bu stratejiyle çalışan
            # oturumların canlıda karar verilmiş örnekleri.
            live = [
                float(r["live_decision_latency_ms"])
                for r, _ in chosen
                if r.get("live_strategy") == r["strategy"] and r.get("live_decision_latency_ms") not in ("", None)
            ]
            out.update(
                live_latency_n=len(live),
                live_latency_median_ms=percentile(live, 50),
                live_latency_p95_ms=percentile(live, 95),
            )
            results.append(out)
    return results


def _rate_text(row: dict, name: str) -> str:
    x, n = row[f"{name}_x"], row[f"{name}_n"]
    if not n:
        return "0/0"
    return f"{x}/{n} %{100 * x / n:.0f} [{100 * row[f'{name}_ci_low']:.0f}-{100 * row[f'{name}_ci_high']:.0f}]"


def print_table(results: list) -> None:
    header = (
        f"{'strateji':<10} {'W':>5} {'lead':>4} {'asr':>8} {'min':>5} {'kaynak':>6} {'alt küme':>12} "
        f"{'n':>3} {'kararsız':>8} {'trunc':>5}  {'yanlış susma':<20} {'yakalama':<20} {'diğerde susma':<20} "
        f"{'replay gecikmesi*':>18} {'canlı gecikme**':>16}"
    )
    print(header)
    for r in results:
        lat = (
            f"{r['latency_median_ms']:.0f}/{r['latency_p95_ms']:.0f} ms" if r["latency_median_ms"] is not None else "-"
        )
        live_lat = (
            f"{r['live_latency_median_ms']:.0f}/{r['live_latency_p95_ms']:.0f} ms"
            if r["live_latency_median_ms"] is not None
            else "-"
        )
        print(
            f"{(r['strategy'] + ('-' + r['model'] if r.get('model') else '')):<10} {r['applied_window_ms']:>5} {r['lead_ms']:>4} {r['asr_at_ms']:>8} "
            f"{r['min_duration_ms']:>5} {r['asr_source']:>6} {r['subset']:>12} {r['n_labeled']:>3} "
            f"{r['n_undecided']:>8} {r['n_truncated']:>5}  {_rate_text(r, 'false_stop'):<20} "
            f"{_rate_text(r, 'catch'):<20} {_rate_text(r, 'other_stop'):<20} {lat:>18} {live_lat:>16}"
        )
    print("oranlar: x/n %oran [%95 Wilson]; belirsiz etiketler ve karar verilmeyenler oranlara girmez")
    print("* replay gecikmesi medyan/p95: onset'ten kesim anına (kesim anı, ana döngü gecikmesi hariç)")
    print(
        "** canlı gecikme medyan/p95: canlı decision_latency_ms (ana döngü gecikmesi dahil; yalnızca canlıda "
        "bu stratejiyle kaydedilmiş oturumlar). Raporda bu kullanılır."
    )
    for r in results:
        if r["subset"] == "all" and r.get("y2_threshold_reachable") is False:
            print(
                f"UYARI: duration W{r['applied_window_ms']}: eşik ulaşılamaz (eşik {r['min_duration_ms']} ms > "
                f"pencerede en fazla {r['y2_max_voiced_ms']} ms sesli süre): her karar IGNORE"
            )
        if r["subset"] == "all" and r["flagged_sessions"]:
            print(f"UYARI: {r['strategy']} W{r['applied_window_ms']}: işaretli oturumlar: {r['flagged_sessions']}")
        if r["subset"] == "all" and r["n_labels_missing"]:
            print(
                f"UYARI: {r['strategy']} W{r['applied_window_ms']}: tekrarda SPEAK satırı olmayan "
                f"{r['n_labels_missing']} etiketli örnek: {r['labels_missing']}"
            )


def write_results(results: list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(CONFIG_KEYS) + [
        "subset", "n_labeled", "n_decided", "n_undecided", "n_truncated", "n_labels_missing", "labels_missing",
        "flagged_sessions", "y2_threshold_reachable", "y2_max_voiced_ms",
    ]
    for name, _, _ in RATES:
        fields += [f"{name}_x", f"{name}_n", f"{name}_rate", f"{name}_ci_low", f"{name}_ci_high"]
    fields += ["latency_n", "latency_median_ms", "latency_p95_ms"]
    fields += ["live_latency_n", "live_latency_median_ms", "live_latency_p95_ms"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for r in results:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def main(argv=None) -> list:
    p = argparse.ArgumentParser(description="Etiketler + tekrar sonuçlarından strateji metrikleri.")
    p.add_argument("--labels", nargs="+", default=[str(LABELS_DIR / "*.csv")])
    p.add_argument("--replay", nargs="+", default=[str(REPLAY_DIR / "*.csv")])
    p.add_argument("--labeler", default=None, help="yalnızca bu etiketleyici (varsayılan: uyuşan etiketler)")
    p.add_argument("--out", type=Path, default=EVAL_DIR / "evaluation.csv")
    args = p.parse_args(argv)

    label_files, replay_files = _expand(args.labels), _expand(args.replay)
    if not label_files or not replay_files:
        raise SystemExit(f"etiket ({len(label_files)}) ya da tekrar ({len(replay_files)}) dosyası bulunamadı")
    labels = load_labels(label_files)
    resolved, disagreements = resolve_labels(labels, args.labeler)
    replay_rows = [row for path in replay_files for row in read_csv(path)]
    counts = Counter(resolved.values())
    print(
        f"etiket dosyası {len(label_files)}, tekrar dosyası {len(replay_files)}; örnek {len(resolved)} "
        f"({', '.join(f'{k} {v}' for k, v in sorted(counts.items()))}); uyuşmayan {disagreements}"
    )
    pairs = kappas(labels)
    for a, b, n, k in pairs:
        print(f"Cohen kappa {a}-{b}: {'-' if k is None else f'{k:.3f}'} (n={n})")

    results = evaluate(replay_rows, resolved)
    print_table(results)
    write_results(results, args.out)
    if pairs:
        kappa_path = args.out.with_name(args.out.stem + "_kappa.csv")
        with open(kappa_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["labeler_a", "labeler_b", "n", "kappa"])
            for a, b, n, k in pairs:
                writer.writerow([a, b, n, None if k is None else round(k, 4)])
    print(f"CSV: {args.out}")
    return results


if __name__ == "__main__":
    main()
