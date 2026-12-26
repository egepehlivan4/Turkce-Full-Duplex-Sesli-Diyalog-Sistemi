"""
Y3 (bağlamsız) ve Y5 (bağlama duyarlı) sınıflandırıcıları eğitir.

  Y3 = akustik + ASR özellikleri, Y5 = Y3 + bağlam (aradaki TEK fark bağlam; H1).
  LightGBM, 3 sınıf (backchannel / interruption / other), her karar penceresi
  (300/500/750) için ayrı model, sabit seed, az veriye uygun küçük ağaçlar.

Veri: etiketli oturumlar "never" stratejisiyle tekrar oynatılır (tools/
replay_session.py, aynı DecisionEngine); her pencerenin snapshot'ından
modules/features.extract ile özellik çıkarılır. Yalnızca SPEAK fazındaki,
truncated olmayan, etiketli (unclear değil) konuşmalar.

Değerlendirme oturum bazında (LOSO): her seferinde bir oturum dışarıda.

INTERRUPT eşiği, modelin eğitildiği örneklerin KENDİ olasılıklarından değil,
eğitim verisinin out-of-fold olasılıklarından seçilir (oof_probs): eğitimde
>= 3 oturum varsa oturum bazlı iç çapraz doğrulama, daha azsa sınıf dengeli
5 katlı. Söz kesme yakalama >= hedef (%85) olacak en yüksek eşik. Model
(LOSO katında da, son modelde de) eğitim verisinin TAMAMIYLA kurulur.

Çıktı: results/models/<ad>/
  meta.json            özellik listesi/sürümü/kod özeti, ayarlar, veri özeti,
                       eşikler, özellik önemleri, uyarılar
  y3_w300.txt ...      LightGBM modelleri (tüm veriyle)
  dataset.csv          örnekler (özellikler dahil; compare_methods.py okur)
  oof.csv              LOSO tahminleri (dışarıda bırakılan oturum)

Süreçler: veri (replay: silero/torch, whisper) bu süreçte hazırlanır ve
dataset.csv'ye yazılır; LightGBM ayrı bir Python sürecinde eğitir
(--from-dataset). Sebep: torch ve LightGBM farklı OpenMP kopyaları getirebilir
(macOS'ta aynı süreçte "OMP: Error #15" ile çöker). LightGBM'i torch yüklü bir
süreçte çağırmak açık hata verir.

Çalıştırma:
    python tools/train_classifier.py                       # etiketi olan tüm oturumlar
    python tools/train_classifier.py 20270101_100000 20270102_100000 --labeler yonerge
"""

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402  (torch'suz)
from config import SETTINGS  # noqa: E402
from modules import features as ft  # noqa: E402
from modules import tree_model  # noqa: E402
from modules.tree_model import ModelMismatchError  # noqa: E402,F401  (dışarıya da buradan)

# replay_session (-> modules.vad -> torch) yalnızca veri hazırlarken yüklenir.

CLASSES = ("backchannel", "interruption", "other")
INTERRUPTION = CLASSES.index("interruption")
SETS = ("y3", "y5")
# Alt kümeler: SORUYU CEVAPLA yalnızca soru cümlesinden sonra çıktığı için
# bağlamı ele verir; "no_answer" bu yönergeleri hem eğitimden hem testten çıkarır.
SUBSETS = {"all": lambda s: True, "no_answer": lambda s: s.get("cue_type") != "answer"}
MIN_SESSION_SAMPLES = 10
DEMO_NOTE = "yalnızca demo, başarı ölçüsü değildir"
MODELS_DIR = SETTINGS.base_dir / "results" / "models"
LABELS_DIR = SETTINGS.base_dir / "results" / "labels"
MIN_SAMPLES, MIN_SESSIONS = 100, 3
GROUP_CV_MIN_SESSIONS = 3  # eşik için oturum bazlı iç CV; daha azsa sınıf dengeli katlar
N_FOLDS = 5
TARGET_CATCH = 0.85
NUM_ROUNDS = 100
SEED = 0
# Etiketleyicinin 'şüpheli' işaretlediği örneklerin eğitim ağırlığı (label_session: büyük harf B/S/D).
SUSPICIOUS_WEIGHT = 0.5


def lgb_params(seed: int, n_train: int) -> dict:
    """Az veri: sığ ağaçlar, büyük yaprak alt sınırı, L2; deterministik."""
    return {
        "objective": "multiclass",
        "num_class": len(CLASSES),
        "learning_rate": 0.05,
        "num_leaves": 7,
        "max_depth": 3,
        "min_data_in_leaf": max(2, min(10, n_train // 10)),
        "min_sum_hessian_in_leaf": 1e-3,
        "min_data_in_bin": 1,
        "feature_fraction": 0.9,
        "lambda_l2": 1.0,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": 1,
        "verbose": -1,
    }


def lightgbm():
    """LightGBM modülü; torch yüklü süreçte açık hata (OpenMP çakışması)."""
    if "torch" in sys.modules:
        raise RuntimeError(
            "LightGBM, torch yüklü bir süreçte çalıştırılmaz (iki OpenMP kopyası; macOS'ta süreç çöker). "
            "Eğitimi 'train_classifier.py --from-dataset <klasör>' ile ayrı süreçte çalıştırın."
        )
    import lightgbm as lgb

    return lgb


# --- veri ------------------------------------------------------------------


def resolve_exclude(choice: list, samples: list) -> tuple:
    """--exclude-features: "auto" -> yönergeli veride (en az bir örnek yönerge
    türlü; cue_type) ("position",), yoksa (); "none" -> (); diğerleri aynen."""
    if "none" in choice:
        if len(choice) > 1:
            raise SystemExit("--exclude-features none başka grupla birlikte verilemez")
        return ()
    groups = [g for g in choice if g != "auto"]
    if "auto" in choice and any(s.get("cue_type") for s in samples):
        groups.append("position")  # yönerge planı konumu türe bağlayabilir (20261225_215525)
    return tuple(dict.fromkeys(groups))


def load_cue_types(files: list) -> dict:
    out = {}
    for path in files:
        for row in ev.read_csv(path):
            if row.get("cue_type"):
                out[(row["session"], int(row["utt"]))] = row["cue_type"]
    return out


def load_suspicious(files: list) -> set:
    """Herhangi bir etiketleyicinin şüpheli (suspicious=1) işaretlediği (oturum, utt)."""
    out = set()
    for path in files:
        for row in ev.read_csv(path):
            if str(row.get("suspicious") or "").strip().lower() in ("1", "true", "evet"):
                out.add((row["session"], int(row["utt"])))
    return out


def session_samples(session, labels: dict, cue_types: dict, asr, vad_factory, skipped: Counter,
                    weights: dict | None = None) -> list:
    """Bir oturumun etiketli SPEAK konuşmaları x pencereler -> örnekler."""
    import replay_session as rs

    cfg = rs.session_config(session.start, {})
    trace = rs.run_vad(session.mic, cfg, vad_factory)
    snaps = {}

    def hook(row, window_ms, snapshot):
        snaps[(row["utt"], window_ms)] = snapshot

    rows = rs.replay_session(session, cfg, "never", asr, trace=trace, on_snapshot=hook)
    samples, seen = [], set()
    for row in rows:
        key = (session.name, row["live_utt"])
        label = labels.get(key) if row["live_utt"] is not None else None
        if label is None:
            continue
        seen.add(key)
        if label not in CLASSES:
            skipped[f"label_{label}"] += 1
            continue
        if row["phase"] != "speak":
            skipped["not_speak"] += 1
            continue
        for w in cfg.windows_ms:
            snap = snaps.get((row["utt"], w))
            if snap is None:
                skipped[f"no_snapshot_w{w:g}"] += 1
                continue
            if row["windows"].get(w, {}).get("truncated"):
                skipped[f"truncated_w{w:g}"] += 1
                continue
            f = ft.extract(snap)
            samples.append(
                {
                    "session": session.name,
                    "utt": row["live_utt"],
                    "window_ms": float(w),
                    "label": label,
                    "cue_type": cue_types.get(key, ""),
                    "weight": (weights or {}).get(key, 1.0),
                    "onset_ms": row["onset_ms"],
                    "start_ms": row["start_ms"],
                    "cut_ms": round(snap.end_ms - snap.onset_ms, 1),
                    "voiced_ms": round(snap.voiced_ms, 1),
                    "compute_ms": round(f.compute_ms, 3),
                    # Y4 (llm_judge) için karar anındaki metinler
                    "ctx_prev_sentence": snap.context.prev_sentence or "",
                    "ctx_current_spoken": snap.context.current_spoken or "",
                    "asr_text": snap.asr.text if snap.asr is not None else "",
                    "asr_available": int(snap.asr is not None),
                    **f.values,
                }
            )
    for key in labels:
        if key[0] == session.name and key not in seen and labels[key] in CLASSES:
            skipped["label_without_replay_row"] += 1
    return samples


def drop_small_sessions(samples: list, minimum: int) -> tuple:
    """Geçerli konuşması minimum'dan az olan oturumları çıkarır.
    Dönüş (kalan örnekler, {oturum: konuşma sayısı})."""
    counts = Counter(session for session, _ in {(s["session"], s["utt"]) for s in samples})
    small = {name: n for name, n in sorted(counts.items()) if n < minimum}
    return [s for s in samples if s["session"] not in small], small


def build_dataset(stems: list, labels: dict, cue_types: dict, asr_factory, vad_factory=None, weights: dict | None = None) -> tuple:
    import replay_session as rs

    vad_factory = vad_factory or rs.make_vad
    samples, skipped = [], Counter()
    for stem in stems:
        session = rs.load_session(stem)
        samples.extend(session_samples(session, labels, cue_types, asr_factory(session), vad_factory, skipped, weights))
    return samples, skipped


DATASET_META = ["session", "utt", "window_ms", "label", "cue_type", "weight", "onset_ms", "start_ms", "cut_ms", "voiced_ms",
                "compute_ms", "ctx_prev_sentence", "ctx_current_spoken", "asr_text", "asr_available"]
TEXT_COLUMNS = ("ctx_prev_sentence", "ctx_current_spoken", "asr_text")


def write_rows(path: Path, rows: list, fields: list) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_dataset(out_dir: Path, samples: list, skipped: Counter, settings: dict | None) -> None:
    """dataset.csv + build.json (atlananlar, ayarlar): eğitim süreci bunları okur."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    import replay_session as rs

    # Deney (katılımcı) oturumlarının metinleri açık CSV'ye yazılmaz (kayıtları yalnızca şifreli).
    rows = [dict(s, **{c: "" for c in TEXT_COLUMNS}) if rs.PARTICIPANT_SESSION.match(s["session"]) else s
            for s in samples]
    write_rows(out_dir / "dataset.csv", rows, DATASET_META + list(ft.FEATURE_SETS["y5"]))
    build = {"skipped": dict(skipped), "settings": settings or {}}
    (out_dir / "build.json").write_text(json.dumps(build, ensure_ascii=False, indent=2), encoding="utf-8")


def read_dataset(path: Path) -> list:
    out = []
    for row in ev.read_csv(path):
        r = dict(row)
        r["utt"] = int(r["utt"])
        r["weight"] = float(r.get("weight") or 1.0)  # eski veri: ağırlık yok = 1
        for k in ("window_ms", "onset_ms", "start_ms", "cut_ms", "voiced_ms", "compute_ms") + ft.FEATURE_SETS["y5"]:
            r[k] = float(r[k]) if r[k] not in ("", "nan", None) else math.nan
        out.append(r)
    return out


# --- model -----------------------------------------------------------------


def _xy(samples: list, names) -> tuple:
    X = np.array([[s[n] for n in names] for s in samples], dtype=np.float64)
    y = np.array([CLASSES.index(s["label"]) for s in samples], dtype=np.int64)
    return X, y


def _w(samples: list):
    """Örnek ağırlıkları; hepsi 1 ise None (eski davranış birebir)."""
    w = np.array([float(s.get("weight", 1.0)) for s in samples], dtype=np.float64)
    return None if np.all(w == 1.0) else w


def _kw(sw, mask=None) -> dict:
    if sw is None:
        return {}
    return {"sample_weight": sw if mask is None else sw[mask]}


def fit(X: np.ndarray, y: np.ndarray, names, seed: int, rounds: int = NUM_ROUNDS, sample_weight=None):
    """sample_weight: örnek ağırlığı (şüpheli etiket düşük); sınıf dengesi ağırlıklı sayımlarla."""
    lgb = lightgbm()

    sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    counts = np.bincount(y, weights=sw, minlength=len(CLASSES)).astype(float)
    present = counts > 0
    weights = sw * np.where(present[y], sw.sum() / (present.sum() * np.where(present, counts, 1.0)[y]), 0.0)
    data = lgb.Dataset(X, label=y, weight=weights, feature_name=list(names), free_raw_data=False)
    return lgb.train(lgb_params(seed, len(y)), data, num_boost_round=rounds)


def choose_threshold(p_int: np.ndarray, y: np.ndarray, target: float) -> tuple:
    """Söz kesme yakalaması >= target olan EN YÜKSEK eşik (en az yanlış
    susma). Dönüş (eşik, kaynak notu)."""
    scores = np.sort(p_int[y == INTERRUPTION])[::-1]
    if len(scores) == 0:
        return 0.5, "no_interruption"
    k = math.ceil(target * len(scores))
    return float(scores[k - 1]), "ok"


def stratified_folds(y: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Sınıf dengeli kat numaraları (sklearn'süz): her sınıf karıştırılıp
    katlara sırayla dağıtılır; sınıflar arası kaydırma katları dengeler."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=np.int64)
    offset = 0
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        fold[idx] = (np.arange(len(idx)) + offset) % k
        offset += len(idx)
    return fold


def oof_probs(X, y, groups, names, seed, rounds, sw=None) -> tuple:
    """Eşik seçimi için out-of-fold olasılıklar: her örneğin olasılığı onu
    GÖRMEMİŞ bir modelden. >= GROUP_CV_MIN_SESSIONS oturum: oturum bazlı
    (kaynak 'session_cv'); daha az: sınıf dengeli N_FOLDS katlı
    ('stratified_5fold'). Dönüş (olasılıklar, kaynak)."""
    unique = sorted(set(groups))
    if len(unique) >= GROUP_CV_MIN_SESSIONS:
        folds, source = np.array([unique.index(g) for g in groups]), "session_cv"
    else:
        k = min(N_FOLDS, len(y))
        if k < 2:
            raise ValueError(f"eşik için out-of-fold tahmin en az 2 örnek ister ({len(y)} var)")
        folds, source = stratified_folds(y, k, seed), f"stratified_{k}fold"
    probs = np.zeros((len(y), len(CLASSES)))
    for f in np.unique(folds):
        test = folds == f
        probs[test] = fit(X[~test], y[~test], names, seed, rounds, **_kw(sw, ~test)).predict(X[test])
    return probs, source


def oof_threshold(X, y, groups, names, seed, target, rounds, sw=None) -> tuple:
    """(eşik, kaynak) out-of-fold olasılıklardan; interruption yoksa not. Eşik
    ağırlıksız seçilir (yakalama oranı örnek sayısıyla tanımlı)."""
    probs, source = oof_probs(X, y, groups, names, seed, rounds, sw)
    thr, note = choose_threshold(probs[:, INTERRUPTION], y, target)
    return thr, source if note == "ok" else note


def cv_group(session: str) -> str:
    """Çapraz doğrulama grubu: deney oturumunda katılımcı kodu (aynı konuşmacının A/B/alıştırma
    oturumları aynı katmanda kalır; konuşmacı sızmaz), diğerlerinde oturumun kendisi."""
    import replay_session as rs

    m = rs.PARTICIPANT_SESSION.match(session)
    return m.group(1) if m else session


def loso(samples: list, names, seed: int, target: float, rounds: int = NUM_ROUNDS) -> list:
    """Dış LOSO: dışarıda bırakılan her oturum için eşik yalnızca eğitim
    kısmının out-of-fold olasılıklarından (oof_threshold), model eğitim
    kısmının tamamıyla kurulur."""
    X, y = _xy(samples, names)
    sw = _w(samples)
    groups = np.array([cv_group(s["session"]) for s in samples])
    out = []
    for g in sorted(set(groups)):
        test, train = groups == g, groups != g
        if not train.any():
            continue
        thr, thr_source = oof_threshold(X[train], y[train], groups[train], names, seed, target, rounds,
                                        None if sw is None else sw[train])
        model = fit(X[train], y[train], names, seed, rounds, **_kw(sw, train))
        for i in np.flatnonzero(test):
            t0 = time.perf_counter()
            p = model.predict(X[i : i + 1])[0]
            predict_ms = (time.perf_counter() - t0) * 1000.0
            out.append(
                {
                    "session": samples[i]["session"],
                    "utt": samples[i]["utt"],
                    "window_ms": samples[i]["window_ms"],
                    "label": samples[i]["label"],
                    **{f"p_{c}": round(float(p[k]), 6) for k, c in enumerate(CLASSES)},
                    "pred_class": CLASSES[int(np.argmax(p))],
                    "threshold": round(thr, 6),
                    "threshold_source": thr_source,
                    "decision": "INTERRUPT" if p[INTERRUPTION] >= thr else "IGNORE",
                    "predict_ms": round(predict_ms, 3),
                }
            )
    return out


# --- kayıt / yükleme ---------------------------------------------------------


def model_key(feature_set: str, variant: str, subset: str, window_ms: float) -> str:
    return f"{feature_set}_{variant}_{subset}_w{window_ms:g}"


def load_models(model_dir: Path) -> tuple:
    """(meta, {anahtar: Booster}). Özellik sürümü/listesi ya da features.py
    kodu uyuşmazsa ModelMismatchError (kontrol tree_model.check_meta ile ortak)."""
    lgb = lightgbm()

    model_dir = Path(model_dir)
    meta = tree_model.read_meta(model_dir)
    tree_model.check_meta(meta, model_dir)
    models = {}
    for key, info in meta["models"].items():
        booster = lgb.Booster(model_file=str(model_dir / info["file"]))
        if booster.feature_name() != list(info["features"]):
            raise ModelMismatchError(f"{info['file']}: modelin özellik adları meta ile uyuşmuyor")
        models[key] = booster
    return meta, models


def data_summary(samples: list, skipped: Counter) -> dict:
    utts = {(s["session"], s["utt"]): s for s in samples}
    return {
        "n_utterances": len(utts),
        "n_samples": len(samples),
        "sessions": dict(Counter(s["session"] for s in utts.values())),
        "labels": dict(Counter(s["label"] for s in utts.values())),
        "cue_types": dict(Counter(s["cue_type"] or "-" for s in utts.values())),
        "per_window": {f"{w:g}": n for w, n in sorted(Counter(s["window_ms"] for s in samples).items())},
        "skipped": dict(skipped),
    }


def data_warnings(summary: dict) -> list:
    out = []
    if summary["n_utterances"] < MIN_SAMPLES:
        out.append(f"yalnızca {summary['n_utterances']} örnek (< {MIN_SAMPLES})")
    if len(summary["sessions"]) < MIN_SESSIONS:
        out.append(f"yalnızca {len(summary['sessions'])} oturum (< {MIN_SESSIONS}); LOSO güvenilir değil")
    missing = [c for c in CLASSES if not summary["labels"].get(c)]
    if missing:
        out.append(f"sınıf yok: {', '.join(missing)}")
    return out


SHORTCUT_GAP = 0.3  # |AUC - 0,5| bundan büyükse bağlam özelliği tek başına sınıfı ele veriyor


def shortcut_audit(samples: list, features=ft.CONTEXT, gap: float = SHORTCUT_GAP, excluded=()) -> tuple:
    """Kestirme denetimi: her bağlam özelliği TEK BAŞINA geri bildirimi söz
    kesmeden ne kadar ayırıyor (ROC-AUC; söz kesme pozitif, NaN dışarıda).
    Pencere başına. Dönüş ({W: {özellik: {auc, n_int, n_bc}}}, uyarılar).
    |AUC-0,5| > gap: "olası kestirme" (yönergeli veride konum/bağlam türü ele
    verebilir; model sesi değil bunu öğrenir). excluded: modelde olmayan
    özellikler; uyarıları "modelde yok" notuyla ayrı (güvenilirlik uyarısına girmez)."""
    audit, warnings = {}, []
    for w in sorted({s["window_ms"] for s in samples}):
        part = [s for s in samples if s["window_ms"] == w and s["label"] in ("backchannel", "interruption")]
        audit[w] = {}
        for name in features:
            if not part or name not in part[0]:
                continue
            auc, n_pos, n_neg = ev.roc_auc([s[name] for s in part], [s["label"] == "interruption" for s in part])
            used = name not in excluded
            audit[w][name] = {"auc": None if auc is None else round(auc, 4), "n_int": n_pos, "n_bc": n_neg, "in_model": used}
            if auc is not None and abs(auc - 0.5) > gap:
                warnings.append(f"olası kestirme{'' if used else ' (modelde yok: --exclude-features)'}: {name} "
                                f"tek başına geri bildirim / söz kesme AUC {auc:.2f} (W{w:g}, n={n_pos}+{n_neg})")
    return audit, warnings


def warn_banner(warnings: list) -> None:
    if not warnings:
        return
    line = "!" * 72
    print(f"\n{line}\nUYARI: SONUÇLAR GÜVENİLİR DEĞİL\n" + "\n".join(f"  - {w}" for w in warnings) + f"\n{line}\n")


def train(samples: list, skipped: Counter, out_dir: Path, seed: int = SEED, target: float = TARGET_CATCH,
          rounds: int = NUM_ROUNDS, settings: dict | None = None, write_data: bool = True,
          variants=("full",), exclude=()) -> dict:
    """LOSO + son modeller (LightGBM; torch'suz süreçte). exclude: tüm
    modellerden çıkarılan özellik grupları (ör. yönergeli veride "position")."""
    variants = tuple(v for v in variants if v == "full" or v[3:] not in exclude)  # zaten çıkarılmış grup varyantı yok
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = data_summary(samples, skipped)
    excluded_names = [n for g in exclude for n in ft.DROP_GROUPS[g]]
    audit, shortcut_warnings = shortcut_audit(samples, excluded=excluded_names)
    warnings = data_warnings(summary) + [w for w in shortcut_warnings if "modelde yok" not in w]
    warn_banner(warnings)
    if not samples:
        raise SystemExit("Eğitim örneği yok (etiketli SPEAK konuşması bulunamadı).")
    if write_data:
        write_dataset(out_dir, samples, skipped, settings)
    windows = sorted({s["window_ms"] for s in samples})
    oof_rows, models = [], {}
    grid = [(w, subset, variant, name) for w in windows for subset in SUBSETS for variant in variants for name in SETS]
    for w, subset, variant, name in grid:
        part = [s for s in samples if s["window_ms"] == w and SUBSETS[subset](s)]
        if not part:
            continue
        names = ft.variant_features(name, variant, exclude)
        fold_rows = loso(part, names, seed, target, rounds)
        oof_rows.extend(dict(r, set=name, variant=variant, subset=subset) for r in fold_rows)
        X, y = _xy(part, names)
        sw = _w(part)
        model = fit(X, y, names, seed, rounds, **_kw(sw))  # son model: tüm eğitim verisi
        groups = np.array([cv_group(s["session"]) for s in part])
        thr, source = oof_threshold(X, y, groups, names, seed, target, rounds, sw)  # eşik: out-of-fold'dan
        key = model_key(name, variant, subset, w)
        fname = f"{key}.txt"
        model.save_model(str(out_dir / fname))
        exported = tree_model.export_booster(model)  # canlı sistem bunu kullanır (lightgbm'siz)
        (out_dir / f"{key}.json").write_text(json.dumps(exported), encoding="utf-8")
        gain = model.feature_importance(importance_type="gain")
        models[key] = {
            "set": name,
            "variant": variant,
            "subset": subset,
            "window_ms": w,
            "file": fname,
            "json": f"{key}.json",
            "features": list(names),
            "threshold": round(thr, 6),
            "threshold_source": source,
            "n_train": len(part),
            "importance_gain": {n: round(float(g), 4) for n, g in sorted(zip(names, gain), key=lambda t: -t[1])},
        }
    write_rows(out_dir / "oof.csv", oof_rows, ["set", "variant", "subset", "session", "utt", "window_ms", "label", "p_backchannel",
                                               "p_interruption", "p_other", "pred_class", "threshold",
                                               "threshold_source", "decision", "predict_ms"])
    lgb = lightgbm()
    meta = {
        "tool": "train_classifier",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": (settings or {}).get("git_commit"),
        "feature_version": ft.FEATURE_VERSION,
        "feature_signature": ft.feature_signature(),
        "feature_sets": {name: list(ft.FEATURE_SETS[name]) for name in SETS},
        "classes": list(CLASSES),
        "lightgbm_version": lgb.__version__,
        "params": lgb_params(seed, 0) | {"min_data_in_leaf": "max(2, min(10, n_train // 10))"},
        "num_rounds": rounds,
        "seed": seed,
        "target_catch": target,
        "variants": list(variants),
        "excluded_groups": list(exclude),
        "excluded_features": [n for g in exclude for n in ft.DROP_GROUPS[g]],
        "subsets": list(SUBSETS),
        "settings": settings or {},
        "note": DEMO_NOTE if (settings or {}).get("demo") else None,
        "data": summary,
        "warnings": warnings,
        "shortcut_audit": {f"{w:g}": v for w, v in audit.items()},
        "shortcut_warnings": shortcut_warnings,
        "models": models,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if meta["note"]:
        write_demo_info(out_dir, meta)
    return meta


def write_demo_info(out_dir: Path, meta: dict) -> None:
    d = meta["data"]
    lines = [
        f"# {out_dir.name}: YALNIZCA DEMO, BAŞARI ÖLÇÜSÜ DEĞİLDİR",  # (str.upper Türkçe i/İ'yi bozar)
        "",
        f"Bu model {DEMO_NOTE}. Eğitim oturumları: {', '.join(sorted(d['sessions']))} "
        f"({d['n_utterances']} konuşma; etiketler {d['labels']}; yönergeler {d['cue_types']}).",
        "",
        "Tek oturumla oturum bazında çapraz doğrulama yapılamaz: başarı oranı HESAPLANMADI ve YAZILMADI.",
        "Eşikler out-of-fold olasılıklardan (tek oturum: sınıf dengeli 5 katlı) seçildi, modelin eğitildiği "
        "örneklerin kendi olasılıklarından değil. Son model tüm eğitim verisiyle kuruldu.",
        "Amaç: canlı ve çevrimdışı hattın (tree_model, features, strateji, log) uçtan uca çalıştığını göstermek.",
        "",
        f"Oluşturma: {meta['created']}, git {meta['git_commit']}, özellik sürümü {meta['feature_version']}.",
    ]
    (out_dir / "BILGI.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_training(meta: dict, oof_rows_path: Path) -> None:
    d = meta["data"]
    if meta.get("excluded_groups"):
        print(f"tüm modellerden çıkarılan özellikler: {', '.join(meta['excluded_features'])}")
    print(f"örnek: {d['n_utterances']} konuşma, {len(d['sessions'])} oturum; etiket {d['labels']}; atlanan {d['skipped']}")
    for w, feats in (meta.get("shortcut_audit") or {}).items():
        print(f"kestirme denetimi W{w} (bağlam özelliği tek başına, AUC; * modelde yok): "
              + ", ".join(f"{k}{'' if v.get('in_model', True) else '*'} "
                          + (f"{v['auc']:.2f}" if v["auc"] is not None else "-") for k, v in feats.items()))
    rows = ev.read_csv(oof_rows_path)
    if meta.get("note"):
        print(f"NOT: {meta['note']}")
        rows = []  # demo: başarı oranı yazılmaz
    if not rows:
        print("LOSO yok (tek oturum ya da demo): başarı oranı hesaplanmadı ve yazılmadı. "
              "Eşikler out-of-fold olasılıklardan (threshold_source).")
    for key, info in meta["models"].items():
        if not rows:
            print(f"{key:24s} eşik {info['threshold']:.3f} ({info['threshold_source']}); önemli: "
                  + ", ".join(list(info["importance_gain"])[:3]))
            continue
        part = [r for r in rows if (r["set"], r["variant"], r["subset"]) == (info["set"], info["variant"], info["subset"])
                and float(r["window_ms"]) == info["window_ms"]]
        inter = [r for r in part if r["label"] == "interruption"]
        back = [r for r in part if r["label"] == "backchannel"]
        caught = sum(r["decision"] == "INTERRUPT" for r in inter)
        false = sum(r["decision"] == "INTERRUPT" for r in back)
        top = ", ".join(list(info["importance_gain"])[:3])
        print(
            f"{key:24s} eşik {info['threshold']:.3f} ({info['threshold_source']}); LOSO yakalama {caught}/{len(inter)}, "
            f"yanlış susma {false}/{len(back)}; önemli: {top}"
        )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Y3/Y5 LightGBM sınıflandırıcı (LOSO).")
    ap.add_argument("sessions", nargs="*", help="oturumlar (boş: etiket dosyalarındaki tüm oturumlar)")
    ap.add_argument("--labels-dir", type=Path, default=LABELS_DIR)
    ap.add_argument("--labeler", default=None, help="yalnızca bu etiketleyici (ör. yonerge); boş: uyuşan etiketler")
    ap.add_argument("--name", default="default", help="results/models/<ad>")
    ap.add_argument("--out", type=Path, default=MODELS_DIR)
    ap.add_argument("--asr", choices=["model", "log", "none"], default="model",
                    help="karar tiny'si: model (bu makinede, varsayılan), log, none")
    ap.add_argument("--asr-latency-ms", type=float, default=150.0)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--target-catch", type=float, default=TARGET_CATCH)
    ap.add_argument("--rounds", type=int, default=NUM_ROUNDS)
    ap.add_argument("--exclude", nargs="+", default=[], action="extend", metavar="OTURUM",
                    help="bu oturumları kullanma")
    ap.add_argument("--min-session-samples", type=int, default=MIN_SESSION_SAMPLES,
                    help=f"bundan az geçerli örneği olan oturum dışarıda kalır (varsayılan {MIN_SESSION_SAMPLES})")
    ap.add_argument("--drop-features", nargs="+", default=[], action="extend", choices=sorted(ft.DROP_GROUPS),
                    help="ek model varyantı: bu özellik grubu olmadan (compare ayrı gösterir)")
    ap.add_argument("--demo", action="store_true",
                    help=f"demo modeli: meta ve BILGI.md '{DEMO_NOTE}' der; başarı oranı yazılmaz")
    ap.add_argument("--dataset-only", action="store_true",
                    help="yalnızca dataset.csv + build.json yaz (eğitme); ör. başka oturumlarda denemek için")
    ap.add_argument("--suspicious-weight", type=float, default=SUSPICIOUS_WEIGHT,
                    help="etiketleyicinin şüpheli işaretlediği örneklerin ağırlığı (0-1; 1 = fark yok)")
    ap.add_argument("--exclude-features", nargs="+", default=["auto"], choices=["auto", "none", *sorted(ft.DROP_GROUPS)],
                    help="TÜM modellerden çıkarılan gruplar. auto (varsayılan): yönergeli veride (cue_type'lı "
                         "etiketler) 'position', doğal veride hiçbiri; none: hiçbiri")
    ap.add_argument("--from-dataset", type=Path, default=None,
                    help="(iç kullanım) bu klasördeki dataset.csv + build.json ile yalnızca eğit")
    return ap


def train_from_dataset(model_dir: Path, seed: int, target: float, rounds: int, drop=()) -> dict:
    model_dir = Path(model_dir)
    build = json.loads((model_dir / "build.json").read_text(encoding="utf-8"))
    samples = read_dataset(model_dir / "dataset.csv")
    variants = ("full",) + tuple(f"no_{g}" for g in drop)
    exclude = tuple(build["settings"].get("exclude_features") or ())
    meta = train(samples, Counter(build["skipped"]), model_dir, seed, target, rounds, build["settings"],
                 write_data=False, variants=variants, exclude=exclude)
    print_training(meta, model_dir / "oof.csv")
    warn_banner(meta["warnings"])
    print(f"model: {model_dir}")
    return meta


def main(argv=None, vad_factory=None, model_asr=None) -> dict:
    args = build_parser().parse_args(argv)
    if args.from_dataset is not None:
        return train_from_dataset(args.from_dataset, args.seed, args.target_catch, args.rounds, args.drop_features)

    import replay_session as rs
    from modules.controller import read_git_commit

    files = sorted(Path(args.labels_dir).glob("*.csv"))
    labels, disagreements = ev.resolve_labels(ev.load_labels(files), args.labeler)
    if disagreements:
        print(f"UYARI: {disagreements} örnekte etiketleyiciler uyuşmuyor; bunlar atlandı")
    names = args.sessions or sorted({s for s, _ in labels})
    excluded = sorted({Path(e).stem for e in args.exclude})
    names = [n for n in names if Path(n).stem not in excluded]
    if excluded:
        print(f"dışarıda (--exclude): {', '.join(excluded)}")
    stems = [rs.resolve_stem(n) for n in names]
    cache = {} if model_asr is None else {"_": model_asr}

    def asr_factory(session):
        if model_asr is not None and args.asr == "model":
            return model_asr
        return rs.make_asr(args.asr, session, rs.session_config(session.start, {}), args.asr_latency_ms, cache)

    if not 0.0 < args.suspicious_weight <= 1.0:
        raise SystemExit("--suspicious-weight 0 ile 1 arasında olmalı")
    suspicious = load_suspicious(files)
    weights = {key: args.suspicious_weight for key in suspicious}
    samples, skipped = build_dataset(stems, labels, load_cue_types(files), asr_factory, vad_factory, weights)
    samples, small = drop_small_sessions(samples, args.min_session_samples)
    for name, n in small.items():
        print(f"dışarıda: {name} ({n} geçerli örnek < {args.min_session_samples})")
        skipped["session_too_small"] += n
    if not samples:
        warn_banner(data_warnings(data_summary(samples, skipped)))
        raise SystemExit(f"Eğitim örneği yok (etiketli SPEAK konuşması bulunamadı); atlanan: {dict(skipped)}")
    out_dir = Path(args.out) / args.name
    settings = {"sessions": sorted({s["session"] for s in samples}), "excluded": excluded,
                "excluded_small": small, "min_session_samples": args.min_session_samples,
                "drop_features": args.drop_features, "exclude_features": list(resolve_exclude(args.exclude_features, samples)),
                "demo": args.demo, "labeler": args.labeler, "asr": args.asr,
                "asr_latency_ms": args.asr_latency_ms, "replay_strategy": "never",
                "suspicious_weight": args.suspicious_weight,
                "n_suspicious": sum(1 for s in samples if s.get("weight", 1.0) != 1.0 and s["window_ms"] == samples[0]["window_ms"]),
                "git_commit": read_git_commit(SETTINGS.base_dir)}
    write_dataset(out_dir, samples, skipped, settings)
    if args.dataset_only:
        summary = data_summary(samples, skipped)
        print(f"veri: {out_dir} ({summary['n_utterances']} konuşma, {summary['labels']}; atlanan {summary['skipped']})")
        return {"data": summary, "dataset_only": True}
    # LightGBM ayrı süreçte: bu süreçte torch (silero) yüklü.
    cmd = [sys.executable, str(Path(__file__).resolve()), "--from-dataset", str(out_dir), "--seed", str(args.seed),
           "--target-catch", str(args.target_catch), "--rounds", str(args.rounds)]
    if args.drop_features:
        cmd += ["--drop-features", *args.drop_features]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    print(result.stdout, end="")
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr, end="")
        raise RuntimeError(f"eğitim süreci başarısız (çıkış {result.returncode})")
    return json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
