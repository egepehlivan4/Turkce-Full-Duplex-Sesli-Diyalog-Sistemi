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
