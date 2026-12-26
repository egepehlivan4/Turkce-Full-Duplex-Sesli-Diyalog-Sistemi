"""
Sınıflandırıcı (Y3/Y5) özellikleri. Girdi YALNIZCA DecisionSnapshot: canlı ve
çevrimdışı (tools/train_classifier.py) aynı fonksiyon. Snapshot karar anına
(end_ms) kadar kesildiği için gelecekteki ses/metin/final ASR sızmaz.

Gruplar:
  ACOUSTIC  voiced_ms, VAD olasılığı özetleri, gürültü tabanına göre enerji
            (ortalama/en yüksek/eğim, dB), F0 (25 ms çerçeve; ortalama, eğim,
            sesli oran)
  ASR       metin var mı, kelime sayısı, no_speech_prob, avg_logprob, ilk
            kelimelerin sözlük grupları (onay, durdurma, itiraz, soru)
  CONTEXT   current/prev_is_question, söylenen kelime sayısı, cümle başından
            geçen süre. Cümlenin TOPLAM uzunluğu KULLANILMAZ (geleceği sızdırır).

Eksik değer NaN (LightGBM NaN'ı kendisi işler). Y3 = ACOUSTIC + ASR,
Y5 = Y3 + CONTEXT: aradaki tek fark bağlam.
"""

import hashlib
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.textproc import collapse_repeats
from modules.context import is_question, turkish_lower

FEATURE_VERSION = "2"  # özellik anlamı değişince artır (eski modeller yüklenmez)

FRAME_MS = 25.0
HOP_MS = 10.0
F0_MIN_HZ, F0_MAX_HZ = 70.0, 400.0
F0_VOICING = 0.45  # normalize otokorelasyon tepe eşiği
FLOOR_PERCENTILE = 20.0  # gürültü tabanı: onset öncesi çerçevelerin dB yüzdeliği
FIRST_WORDS = 3

ACOUSTIC = (
    "cut_ms",
    "voiced_ms",
    "vad_mean",
    "vad_max",
    "vad_min",
    "vad_last",
    "vad_frac_voiced",
    "energy_mean_db",
    "energy_max_db",
    "energy_slope_db_s",
    "f0_mean_hz",
    "f0_slope_hz_s",
    "f0_voiced_frac",
)
ASR = (
    "asr_has_text",
    "asr_n_words",
    "asr_no_speech_prob",
    "asr_avg_logprob",
    "asr_repeat",
    "lex_onay",
    "lex_durdurma",
    "lex_itiraz",
    "lex_soru",
)
CONTEXT = (
    "ctx_current_is_question",
    "ctx_prev_is_question",
    "ctx_spoken_words",
    "ctx_ms_since_sentence_start",
)
FEATURE_SETS = {"y3": ACOUSTIC + ASR, "y5": ACOUSTIC + ASR + CONTEXT}
# --drop-features ile çıkarılabilen gruplar (ör. "energy": modelin yalnızca
# ses seviyesini ezberleyip ezberlemediğini görmek için). "position": tepkinin
# cümle içindeki yeri; yönergeli veride yönerge planı türü ele verebildiği için
# (20261225_215525) orada varsayılan dışarıda (train_classifier --exclude-features),
# doğal veride kullanılır. Özellikler HESAPLANMAYA devam eder.
DROP_GROUPS = {
    "energy": ("energy_mean_db", "energy_max_db", "energy_slope_db_s"),
    "position": ("ctx_spoken_words", "ctx_ms_since_sentence_start"),
}


def variant_features(feature_set: str, variant: str = "full", exclude=()) -> tuple:
    """"full" ya da "no_<grup>" (DROP_GROUPS) için özellik listesi; exclude:
    modelin tüm varyantlarından çıkarılan gruplar (meta.json excluded_groups)."""
    unknown = [g for g in exclude if g not in DROP_GROUPS]
    if unknown:
        raise ValueError(f"bilinmeyen özellik grubu: {unknown}")
    names = tuple(n for n in FEATURE_SETS[feature_set] if not any(n in DROP_GROUPS[g] for g in exclude))
    if variant == "full":
        return names
    group = variant[3:] if variant.startswith("no_") else None
    if group not in DROP_GROUPS:
        raise ValueError(f"bilinmeyen özellik varyantı: {variant!r} (full ya da no_<{'|'.join(DROP_GROUPS)}>)")
    return tuple(n for n in names if n not in DROP_GROUPS[group])

# İlk kelimelerde aranır (tek kelime ya da iki kelimelik ifade).
LEXICON = {
    "onay": {"evet", "hı", "hıhı", "hıı", "hm", "hmm", "he", "tamam", "peki", "anladım", "olur", "doğru", "aynen",
             "tabii", "tabi", "elbette", "iyi", "güzel"},
    "durdurma": {"dur", "durun", "bekle", "bekleyin", "sus", "yeter", "pardon", "affedersiniz", "bir dakika",
                 "bir saniye", "bi dakika", "bi saniye", "dakika", "saniye"},
    "itiraz": {"hayır", "yok", "ama", "olmaz", "yanlış", "değil", "istemiyorum", "hiç"},
}
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


@dataclass(frozen=True)
class Features:
    values: dict  # ad -> float (eksik: NaN)
    compute_ms: float

    def vector(self, names) -> np.ndarray:
        return np.array([self.values[n] for n in names], dtype=np.float64)


def feature_signature() -> str:
    """Bu dosyanın kaynak özeti: model yüklenirken kod uyuşmazlığını yakalar."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


# --- akustik ---------------------------------------------------------------


def _frames(audio: np.ndarray, sr: int) -> np.ndarray:
    n, hop = int(sr * FRAME_MS / 1000), int(sr * HOP_MS / 1000)
    if len(audio) < n:
        return np.zeros((0, n), dtype=np.float64)
    count = 1 + (len(audio) - n) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(count)[:, None]
    return audio.astype(np.float64)[idx]


def _db(frames: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-10)


def _slope(t: np.ndarray, y: np.ndarray) -> float:
    if len(y) < 2 or np.ptp(t) == 0:
        return math.nan
    return float(np.polyfit(t, y, 1)[0])


def _f0(frames: np.ndarray, sr: int) -> np.ndarray:
    """Çerçeve başına F0 (Hz; sessiz/sessiz-olmayan karar: otokorelasyon)."""
    lo, hi = int(sr / F0_MAX_HZ), int(sr / F0_MIN_HZ)
    out = np.full(len(frames), math.nan)
    for i, f in enumerate(frames):
        f = f - f.mean()
        energy = float(np.dot(f, f))
        if energy < 1e-8 or hi >= len(f):
            continue
        ac = np.correlate(f, f, mode="full")[len(f) - 1 :] / energy
        lag = lo + int(np.argmax(ac[lo : hi + 1]))
        if ac[lag] >= F0_VOICING:
            out[i] = sr / lag
    return out


def _acoustic(s) -> dict:
    probs = np.array([p for _, p in s.vad_probs], dtype=np.float64)
    v = {
        "cut_ms": float(s.end_ms - s.onset_ms),
        "voiced_ms": float(s.voiced_ms),
        "vad_mean": float(probs.mean()) if len(probs) else math.nan,
        "vad_max": float(probs.max()) if len(probs) else math.nan,
        "vad_min": float(probs.min()) if len(probs) else math.nan,
        "vad_last": float(probs[-1]) if len(probs) else math.nan,
        "vad_frac_voiced": float(np.mean(probs >= 0.5)) if len(probs) else math.nan,
    }
    frames = _frames(np.asarray(s.audio), s.sample_rate)
    pre = _frames(np.asarray(s.pre_audio), s.sample_rate)
    t = np.arange(len(frames)) * HOP_MS / 1000.0
    if len(frames) and len(pre):
        rel = _db(frames) - float(np.percentile(_db(pre), FLOOR_PERCENTILE))
        v.update(energy_mean_db=float(rel.mean()), energy_max_db=float(rel.max()), energy_slope_db_s=_slope(t, rel))
    else:
        v.update(energy_mean_db=math.nan, energy_max_db=math.nan, energy_slope_db_s=math.nan)
    f0 = _f0(frames, s.sample_rate)
    voiced = ~np.isnan(f0)
    v["f0_voiced_frac"] = float(voiced.mean()) if len(f0) else math.nan
    v["f0_mean_hz"] = float(f0[voiced].mean()) if voiced.any() else math.nan
    v["f0_slope_hz_s"] = _slope(t[voiced], f0[voiced])
    return v


# --- ASR ve bağlam -------------------------------------------------------------


def lexicon_groups(text: str) -> dict:
    """İlk FIRST_WORDS kelimenin düştüğü sözlük grupları (0/1); tekrarlar önce
    normalleştirilir ("Hıhıhıhı" -> "hı hı" -> onay)."""
    words = collapse_repeats(text)[0].split()[:FIRST_WORDS]
    bigrams = {" ".join(words[i : i + 2]) for i in range(len(words) - 1)}
    out = {f"lex_{g}": float(bool((set(words) | bigrams) & terms)) for g, terms in LEXICON.items()}
    out["lex_soru"] = float(bool(words) and (is_question(" ".join(words)) or "?" in text))
    return out


def _asr(s) -> dict:
    a = s.asr
    if a is None:
        return dict.fromkeys(ASR, math.nan)
    text = (a.text or "").strip()
    norm, repeated = collapse_repeats(text)  # ham metin snapshot'ta/logda kalır
    words = norm.split()
    v = {
        "asr_has_text": float(bool(words)),
        "asr_n_words": float(len(words)),
        "asr_repeat": float(repeated),  # tekrarlı üretim (hı hı / gülme / öksürük): yalnızca özellik
        "asr_no_speech_prob": math.nan if a.no_speech_prob is None else float(a.no_speech_prob),
        "asr_avg_logprob": math.nan if a.avg_logprob is None else float(a.avg_logprob),
    }
    v.update(lexicon_groups(text))
    return v


def _context(s) -> dict:
    c = s.context
    speaking = c.ms_since_sentence_start is not None
    return {
        "ctx_current_is_question": float(c.current_is_question) if speaking else math.nan,
        "ctx_prev_is_question": float(c.prev_is_question) if c.prev_sentence is not None else math.nan,
        "ctx_spoken_words": float(c.spoken_words) if speaking else math.nan,
        "ctx_ms_since_sentence_start": float(c.ms_since_sentence_start) if speaking else math.nan,
    }


def extract(snapshot) -> Features:
    """Tüm özellikler (FEATURE_SETS['y5'] sırasıyla) ve hesap süresi."""
    t0 = time.perf_counter()
    values = {**_acoustic(snapshot), **_asr(snapshot), **_context(snapshot)}
    values = {n: values[n] for n in FEATURE_SETS["y5"]}
    return Features(values, (time.perf_counter() - t0) * 1000.0)


def main() -> None:
    from modules.decision import AsrAttempt, DecisionEngine

    sr = 16000
    engine = DecisionEngine(sr, lead_ms=30)
    t = np.arange(sr * 2) / sr
    signal = np.where((t > 1.0) & (t < 1.6), 0.2 * np.sin(2 * np.pi * 150 * t), 0.001).astype(np.float32)
    for i in range(0, len(signal), 320):
        engine.push_audio(signal[i : i + 320], i / sr)
        if (i // 320) % 2:
            end = (i + 320) / sr * 1000
            engine.push_vad(end, 0.9 if 1000 < end < 1600 else 0.05)
    engine.begin(1, 1000.0, 1250.0)
    engine.add_asr(AsrAttempt(300, "evet tamam", 0.1, -0.4, 50, 0, 0))
    f = extract(engine.snapshot(500))
    for k, v in f.values.items():
        print(f"{k:28s} {v:.3f}")
    print(f"compute_ms {f.compute_ms:.2f}")


if __name__ == "__main__":
    main()
