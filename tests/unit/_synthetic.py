"""Sınıflandırıcı testleri için yapay örnekler (torch'suz; LightGBM testleri
ayrı süreçte bunu kullanır)."""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from modules import features as ft  # noqa: E402

CLASSES = ("backchannel", "interruption", "other")


def synthetic_samples(n_sessions=4, per_class=8, seed=0, windows=(300.0, 500.0, 750.0)) -> list:
    """Sınıfa bağlı akustik + ASR özellikleri; bağlam gürültü."""
    rng = np.random.default_rng(seed)
    out, uid = [], 0
    for s in range(n_sessions):
        for label in CLASSES:
            for _ in range(per_class):
                uid += 1
                base = {n: float(rng.normal()) for n in ft.FEATURE_SETS["y5"]}
                if label == "interruption":
                    base.update(voiced_ms=600 + 100 * rng.random(), energy_mean_db=25 + 5 * rng.random(), lex_durdurma=1.0)
                elif label == "backchannel":
                    base.update(voiced_ms=200 + 100 * rng.random(), energy_mean_db=12 + 5 * rng.random(), lex_onay=1.0)
                else:
                    base.update(voiced_ms=250 + 100 * rng.random(), f0_voiced_frac=0.1 * rng.random(), asr_has_text=0.0)
                base["ctx_spoken_words"] = math.nan if rng.random() < 0.2 else base["ctx_spoken_words"]
                base["ctx_prev_is_question"] = float(rng.random() < 0.5)
                base["ctx_current_is_question"] = float(rng.random() < 0.3)
                cue = {"interruption": "answer" if uid % 2 else "interrupt"}.get(label, label)
                for w in windows:
                    out.append(
                        dict(base, session=f"s{s}", utt=uid, window_ms=w, label=label, cue_type=cue, onset_ms=1000.0 * uid,
                             start_ms=1000.0 * uid + 280, cut_ms=w - 30 + uid * 1e-3, voiced_ms=min(base["voiced_ms"], w - 30),
                             compute_ms=1.0)
                    )
    return out


def write_handmade_model(model_dir, threshold=0.5, voiced_split=400.0, windows=(300.0, 500.0, 750.0), note=None,
                         variants=("full",), exclude=(), position_split=None):
    """lightgbm'siz model klasörü: interruption skoru voiced_ms > voiced_split ise
    yüksek; Y5'te ayrıca ctx_prev_is_question = 1 skoru artırır (NaN: sol/düşük)."""
    import json

    from modules import tree_model as tm

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    def stump(names, cls, feature, split, left, right, default_left=True):
        return {"class": cls, "root": 0, "feature": [names.index(feature)], "threshold": [split],
                "default_left": [default_left], "missing": [tm.MISSING["NaN"]], "left": [~0], "right": [~1],
                "leaf_value": [left, right]}

    models = {}
    for name in ("y3", "y5"):
        for variant in variants:
            names = list(ft.variant_features(name, variant, exclude))
            trees = [stump(names, 1, "voiced_ms", voiced_split, -2.0, 2.0), stump(names, 0, "lex_onay", 0.5, 0.0, 1.5)]
            if name == "y5":
                trees.append(stump(names, 1, "ctx_prev_is_question", 0.5, 0.0, 1.0))
            if position_split is not None and "ctx_ms_since_sentence_start" in names:
                # kestirmeli model taklidi: cümlenin ilerisi = sus (yalnızca karşı-olgu testinde)
                trees.append(stump(names, 1, "ctx_ms_since_sentence_start", position_split, 3.0, -3.0))
            if variant == "full":  # enerjili model enerjiye de bakar (varyantlar farklı skor versin)
                trees.append(stump(names, 1, "energy_max_db", 45.0, -0.05, 0.05))
            for w in windows:
                key = f"{name}_{variant}_all_w{w:g}"
                (model_dir / f"{key}.json").write_text(json.dumps(
                    {"format": tm.FORMAT, "num_class": 3, "feature_names": names, "trees": trees}), encoding="utf-8")
                models[key] = {"set": name, "variant": variant, "subset": "all", "window_ms": w, "json": f"{key}.json",
                               "file": f"{key}.txt", "features": names, "threshold": threshold,
                               "threshold_source": "stratified_5fold", "importance_gain": {}}
    meta = {"feature_version": ft.FEATURE_VERSION, "feature_signature": ft.feature_signature(),
            "feature_sets": {k: list(v) for k, v in ft.FEATURE_SETS.items()}, "classes": list(CLASSES),
            "target_catch": 0.85, "models": models, "note": note, "variants": list(variants), "subsets": ["all"],
            "excluded_groups": list(exclude),
            "data": {"n_utterances": 0, "sessions": {}, "labels": {}, "cue_types": {}}}
    (model_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return model_dir
