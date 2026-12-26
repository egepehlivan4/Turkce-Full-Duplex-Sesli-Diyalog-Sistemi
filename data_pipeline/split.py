"""Kaynak bazında bölme ve test kümesi seçimi (önerideki İP1 koşulları).

Koşullar (GEVŞETİLMEZ; sağlanmazsa eksikler yazılır, ok=false; eğitim/doğrulama boş da ok değil):
  test >= 300 örnek; backchannel >= 100, interruption >= 100, other >= 50;
  hiçbir kaynak test kümesinin %20'sinden fazlası değil;
  bölme kaynak bazında (~%70 eğitim / %15 doğrulama / %15 test), aynı kaynak iki bölümde yok.
%20 sınırı için büyük bir kaynağın test örnekleri azaltılır (sınıf ihtiyacına göre
sırayla); dışarıda kalanlar HİÇBİR bölüme girmez (kaynak bütünlüğü).
Seçim deterministik (seed); etiket kaynağı otomatik etiket (plan) ya da elle
doğrulanmış etiket olabilir: nihai test kümesi elle doğrulanmış etiketle yeniden kontrol edilir.
"""

import hashlib
import math

REQUIRED = {"backchannel": 100, "interruption": 100, "other": 50}
MIN_TEST = 300
MAX_SHARE = 0.20
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def _order(sids: list, seed: int) -> list:
    return sorted(sids, key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).hexdigest())


def _cap_samples(samples: list, cap: int, need: dict) -> list:
    """Bir kaynağın test örneklerinden en fazla cap tane: önce ihtiyacı büyük sınıflar, sınıf içinde id sırası."""
    if len(samples) <= cap:
        return list(samples)
    by = {}
    for s in sorted(samples, key=lambda x: x["id"]):
        by.setdefault(s["label"], []).append(s)
    keep = []
    while len(keep) < cap:
        progressed = False
        for lab in sorted(by, key=lambda l: -need.get(l, 0)):
            if by[lab] and len(keep) < cap:
                keep.append(by[lab].pop(0))
                progressed = True
        if not progressed:
            break
    return keep


def _capped_test(test_sources: list, per_source: dict) -> dict:
    """%20 sınırı için sabit nokta: cap = floor(0,2 * T), T = sum(min(n_s, cap))."""
    sizes = {s: len(per_source[s]) for s in test_sources}
    cap = max(sizes.values(), default=0)
    for _ in range(100):
        total = sum(min(n, cap) for n in sizes.values())
        new = math.floor(MAX_SHARE * total)
        if all(min(n, cap) <= new for n in sizes.values()):
            break
        cap = new
    need = dict(REQUIRED)
    return {s: _cap_samples(per_source[s], cap, need) for s in test_sources}


def _counts(samples: list) -> dict:
    out = {k: 0 for k in REQUIRED}
    for s in samples:
        out[s["label"]] = out.get(s["label"], 0) + 1
    return out


def _deficits(test: dict) -> list:
    flat = [x for v in test.values() for x in v]
    c, total, out = _counts(flat), len(flat), []
    if total < MIN_TEST:
        out.append(f"test {total} örnek < {MIN_TEST} ({MIN_TEST - total} eksik)")
    for lab, n in REQUIRED.items():
        if c.get(lab, 0) < n:
            out.append(f"test {lab} {c.get(lab, 0)} < {n} ({n - c.get(lab, 0)} eksik)")
    for sid, v in test.items():
        if total and len(v) > MAX_SHARE * total + 1e-9:
            out.append(f"{sid} test kümesinin %{100 * len(v) / total:.0f}'i > %{MAX_SHARE * 100:.0f}")
    if 0 < len(test) < math.ceil(1 / MAX_SHARE):
        out.append(f"testte {len(test)} kaynak: %{MAX_SHARE * 100:.0f} sınırı için en az {math.ceil(1 / MAX_SHARE)} kaynak gerekir")
    return out


def verify(plan_: dict, labels: dict) -> list:
    """Nihai test kümesi: planın test örnekleri ELLE etiketlerle yeniden sayılır (koşullar aynı,
    gevşetilmez). labels: {kaynak: {id: etiket}}. Dönen liste boşsa koşullar sağlanıyor."""
    test, missing = {}, 0
    for sid, ids in plan_["test_samples"].items():
        got = labels.get(sid, {})
        missing += sum(i not in got for i in ids)
        test[sid] = [{"source": sid, "id": i, "label": got[i]} for i in ids if got.get(i) in REQUIRED]
    out = _deficits(test)
    if missing:
        out.append(f"{missing} test örneği elle etiketlenmemiş")
    return out


def plan(samples: list, seed: int = 0) -> dict:
    """samples: [{"source", "id", "label"}] (label backchannel/interruption/other; diğerleri yok sayılır)."""
    samples = [s for s in samples if s["label"] in REQUIRED]
    per_source = {}
    for s in samples:
        per_source.setdefault(s["source"], []).append(s)
    order = _order(list(per_source), seed)
    n_total = len(samples)
    test_sources, remaining = [], list(order)

    def gain(sid, current):
        c = _counts([x for v in current.values() for x in v])
        have = _counts(per_source[sid])
        return sum(min(have[l], max(0, REQUIRED[l] - c[l])) / REQUIRED[l] for l in REQUIRED)

    def dropped_if(sid):
        trial = _capped_test(test_sources + [sid], per_source)
        return sum(len(per_source[x]) - len(v) for x, v in trial.items())

    # Tüm veri bile koşulu sağlayamıyorsa (sınıf/örnek/kaynak sayısı) eksikler yazılır ve test
    # ~%15'te durur: her kaynağı teste yığıp eğitimi boşaltmak bir şey düzeltmez.
    pool = _deficits({sid: per_source[sid] for sid in order}) if len(order) >= math.ceil(1 / MAX_SHARE) else ["az kaynak"]
    feasible = not [d for d in pool if "eksik" in d or "az kaynak" in d]

    test = {}
    while remaining and (_deficits(test) or not test_sources):
        if not feasible and sum(len(v) for v in test.values()) >= FRACTIONS["test"] * n_total:
            break
        useful = [s for s in remaining if gain(s, test) > 0]
        if not useful:
            if not any("kaynak gerekir" in d or "örnek <" in d for d in _deficits(test)):
                break
            useful = list(remaining)
        # en az örnek ATAN (büyük kaynak eğitimde kalsın), sonra en çok ihtiyaç karşılayan
        best = min(useful, key=lambda s: (dropped_if(s), -gain(s, test), order.index(s)))
        test_sources.append(best)
        remaining.remove(best)
        test = _capped_test(test_sources, per_source)
    # Doğrulama: kalanlardan sırayla, toplamın %15'ine ulaşana kadar; %20'yi aşacak kaynak atlanır
    # (hiçbiri sığmazsa en küçüğü). Geri kalanı eğitim.
    val_sources, val_n = [], 0
    while remaining and val_n < FRACTIONS["val"] * n_total:
        fits = [s for s in remaining if val_n + len(per_source[s]) <= (FRACTIONS["val"] + 0.05) * n_total]
        sid = fits[0] if fits else min(remaining, key=lambda s: len(per_source[s]))
        val_sources.append(sid)
        val_n += len(per_source[sid])
        remaining.remove(sid)
    train_sources = remaining
    test_ids = {sid: sorted(x["id"] for x in v) for sid, v in test.items()}
    dropped = {sid: sorted(set(x["id"] for x in per_source[sid]) - set(test_ids[sid])) for sid in test_sources}
    sizes = {"train": sum(len(per_source[s]) for s in train_sources), "val": val_n,
             "test": sum(len(v) for v in test.values())}
    deficits = _deficits(test)
    for part in ("train", "val"):
        if n_total and sizes[part] == 0:
            deficits.append(f"{part} bölümü boş: test koşulları için tüm kaynaklar kullanıldı (daha çok kaynak gerekir)")
    warnings = []  # koşul değil: hedef orandan sapma (gevşetme yapılmaz, yalnızca yazılır)
    for part, target in FRACTIONS.items():
        if n_total and abs(sizes[part] / n_total - target) > 0.05:
            warnings.append(f"{part} %{100 * sizes[part] / n_total:.0f} (hedef ~%{100 * target:.0f})"
                            + (f": %{MAX_SHARE * 100:.0f} sınırı testte en az {math.ceil(1 / MAX_SHARE)} kaynak ister"
                               if part == "test" and sizes[part] / n_total > target else ""))
    n_dropped = sum(len(v) for v in dropped.values())
    if n_dropped:
        warnings.append(f"%{MAX_SHARE * 100:.0f} sınırı için test kaynaklarından {n_dropped} örnek hiçbir bölüme girmedi")
    return {
        "ok": not deficits, "deficits": deficits, "warnings": warnings, "seed": seed,
        "assignment": {**{s: "train" for s in train_sources}, **{s: "val" for s in val_sources},
                       **{s: "test" for s in test_sources}},
        "test_samples": test_ids, "dropped_from_test_sources": {k: v for k, v in dropped.items() if v},
        "sizes": sizes, "fractions": {k: round(v / n_total, 3) if n_total else 0 for k, v in sizes.items()},
        "test_counts": _counts([x for v in test.values() for x in v]),
        "test_share": {sid: round(len(v) / max(1, sizes["test"]), 3) for sid, v in test.items()},
    }
