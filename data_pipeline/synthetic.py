"""Yapay sesler: uçtan uca deneme ve testler için (gerçek konuşma DEĞİL).

İki konuşmacı harmonik tonlarla (A 120 Hz, B 220 Hz) "kelime kelime"
sentezlenir; senaryodaki olaylar:
  bc_overlap   A konuşurken B kısa "hı hı", A sürdürür        -> backchannel
  bc_long      A konuşurken B 1,3 sn konuşur, A sürdürür      -> backchannel (şüpheli)
  bc_loud      A konuşurken B kısa ama çok yüksek sesle       -> backchannel (şüpheli: enerji)
  interruption A konuşurken B girer, A 0,4 sn sonra susar     -> interruption
  bc_pause     A'nın duraksamasında B "evet", A sürdürür       -> backchannel
  other_pause  A'nın duraksamasında gülme (metin yok)         -> other
Yazılanlar (data/raw/): <k>.wav (karışık), <k>_ch0.wav / _ch1.wav (ayrı
kanallar), sahte arka uç yan dosyaları <k>.wav.diar.json (±40 ms kaymalı, kimi
kısa dönüşler kaçırılmış: gerçekçi ayrıştırma hatası) ve <k>.wav.words.json,
doğruluk <k>.truth.json (yalnızca testler okur) ve data/sources.csv.
"""

import json
from pathlib import Path

import numpy as np

from data_pipeline.audio import write_wav
from data_pipeline.common import SR
from data_pipeline.sources import FIELDS

SENTENCES = [
    "Randevunuzu yarın saat onda alabiliriz.", "Hangi gün sizin için uygun olur?",
    "Kliniğimiz hafta içi akşam altıya kadar açık.", "Sigortanız bu muayeneyi karşılıyor mu?",
    "Doktorumuz önce kısa bir değerlendirme yapacak.", "Sonuçlar genellikle iki gün içinde çıkar.",
    "Size bir hatırlatma mesajı göndereceğiz.", "Daha önce bizde tedavi gördünüz mü?",
]
EVENTS = ["bc_overlap", "interruption", "bc_pause", "other_pause", "bc_long", "bc_loud"]
TRUTH = {"bc_overlap": "backchannel", "bc_long": "backchannel", "bc_loud": "backchannel",
         "interruption": "interruption", "bc_pause": "backchannel", "other_pause": "other"}
WORD_S, GAP_S = 0.30, 0.06
F0 = {"A": 120.0, "B": 220.0}


def _tone(dur: float, f0: float, rng, gain: float) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f0 * (1 + 0.05 * np.sin(2 * np.pi * rng.uniform(2, 4) * t))
    phase = 2 * np.pi * np.cumsum(f) / SR
    x = sum(np.sin(h * phase) / h for h in range(1, 5))
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 0.5
    return (gain * env * x / 2.0).astype(np.float32)


def _laugh(dur: float, rng, gain: float) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    bursts = (np.sin(2 * np.pi * 5 * t) > 0).astype(np.float32)
    return (gain * bursts * rng.normal(0, 0.5, n)).astype(np.float32)


class _Track:
    def __init__(self, total_s: float):
        self.ch = {"A": np.zeros(int(total_s * SR), np.float32), "B": np.zeros(int(total_s * SR), np.float32)}
        self.words, self.turns = [], []

    def say(self, spk: str, t: float, words: list, rng, gain: float = 0.3) -> float:
        start = t
        for w in words:
            seg = _tone(WORD_S, F0[spk], rng, gain)
            i = int(t * SR)
            self.ch[spk][i : i + len(seg)] += seg[: len(self.ch[spk]) - i]
            self.words.append({"start": round(t, 3), "end": round(t + WORD_S, 3), "word": w, "speaker": spk})
            t += WORD_S + GAP_S
        end = t - GAP_S
        self.turns.append({"speaker": spk, "start": start, "end": end})
        return end

    def laugh(self, t: float, dur: float, rng) -> float:
        seg = _laugh(dur, rng, 0.2)
        i = int(t * SR)
        self.ch["B"][i : i + len(seg)] += seg
        self.words.append({"start": round(t, 3), "end": round(t + dur, 3), "event": "gulme", "speaker": "B"})
        self.turns.append({"speaker": "B", "start": t, "end": t + dur})
        return t + dur


def _split(sentence: str) -> list:
    return sentence.split()


def render_source(n_events: int, seed: int) -> tuple:
    """(track, truth) — truth: [{onset_s, label, event}]."""
    rng = np.random.default_rng(seed)
    events = [EVENTS[(seed + i) % len(EVENTS)] for i in range(n_events)]
    track = _Track(total_s=n_events * 9.0 + 6.0)
    truth, t = [], 0.5
    for i, ev in enumerate(events):
        words = _split(SENTENCES[(seed * 3 + i) % len(SENTENCES)])
        if ev in ("bc_overlap", "bc_long", "bc_loud", "interruption"):
            onset = t + 1.4 + rng.uniform(0, 0.2)
            if ev == "interruption":
                n_a = int((onset + 0.4 - t) / (WORD_S + GAP_S)) + 1
                a_end = track.say("A", t, words[:n_a] + ["ve"], rng)
                b_end = track.say("B", onset, ["dur", "bir", "dakika", "şunu", "sorayım", "önce"], rng)
                t = max(a_end, b_end) + 0.6
            else:
                a_end = track.say("A", t, words + ["yani", "bu", "kadar."], rng)
                b_words = {"bc_overlap": ["hı", "hı"], "bc_long": ["evet", "evet", "tabii"],
                           "bc_loud": ["hı"]}[ev]
                track.say("B", onset, b_words, rng, gain=0.9 if ev == "bc_loud" else 0.3)
                t = a_end + 0.5
        else:
            a_end = track.say("A", t, words, rng)
            onset = a_end + 0.3
            if ev == "bc_pause":
                track.say("B", onset, ["evet"], rng)
            else:
                track.laugh(onset, 0.4, rng)
            t = track.say("A", a_end + 1.0, ["peki", "devam", "edelim."], rng) + 0.5
        truth.append({"onset_s": round(onset, 3), "label": TRUTH[ev], "event": ev})
    n = int((t + 0.5) * SR)
    for k in track.ch:
        track.ch[k] = track.ch[k][:n]
    return track, truth


def write_source(raw_dir: Path, sid: str, n_events: int, seed: int, miss_rate: float = 0.1) -> dict:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    track, truth = render_source(n_events, seed)
    rng = np.random.default_rng(seed + 1000)
    noise = rng.normal(0, 0.002, len(track.ch["A"])).astype(np.float32)
    mixed = track.ch["A"] + track.ch["B"] + noise
    write_wav(raw_dir / f"{sid}.wav", mixed)
    write_wav(raw_dir / f"{sid}_ch0.wav", track.ch["A"] + noise)
    write_wav(raw_dir / f"{sid}_ch1.wav", track.ch["B"] + noise)
    diar = []
    for x in track.turns:  # gerçekçi ayrıştırma hatası: kayma, kimi kısa dönüş kaçar
        if x["speaker"] == "B" and x["end"] - x["start"] < 0.5 and rng.uniform() < miss_rate:
            continue
        diar.append({"speaker": "SPK_" + x["speaker"], "start": round(x["start"] + rng.uniform(-0.04, 0.04), 3),
                     "end": round(x["end"] + rng.uniform(-0.04, 0.04), 3)})
    (raw_dir / f"{sid}.wav.diar.json").write_text(json.dumps(diar), encoding="utf-8")
    (raw_dir / f"{sid}.wav.words.json").write_text(json.dumps(track.words, ensure_ascii=False), encoding="utf-8")
    # Ayrı kanallar için sahte metin aynı (kanal başına kelimeler) — pilot temiz kanalı da aynı arka uçla işler.
    for i, spk in enumerate("AB"):
        own = [w for w in track.words if w["speaker"] == spk]
        (raw_dir / f"{sid}_ch{i}.wav.words.json").write_text(json.dumps(own, ensure_ascii=False), encoding="utf-8")
    (raw_dir / f"{sid}.truth.json").write_text(json.dumps(truth), encoding="utf-8")
    return {"source_id": sid, "url": f"https://example.org/yapay/{sid}", "kind": "sohbet",
            "license": "yapay (üretildi)", "permission": "yapay_veri", "local_path": f"raw/{sid}.wav",
            "channels": f"raw/{sid}_ch0.wav;raw/{sid}_ch1.wav", "notes": "YAPAY SES"}


def write_dataset_dir(root: Path, n_sources: int = 6, n_events: int = 12, extra_rows=()) -> list:
    """data/raw + data/sources.csv. extra_rows: elle eklenecek sources satırları (ör. izinsiz kaynak)."""
    import csv

    root = Path(root)
    rows = [write_source(root / "raw", f"yapay_{i:02d}", n_events, seed=i) for i in range(n_sources)]
    rows += list(extra_rows)
    with open(root / "sources.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Yapay kaynaklar üret (gerçek konuşma değil)")
    ap.add_argument("root", type=Path)
    ap.add_argument("--sources", type=int, default=6)
    ap.add_argument("--events", type=int, default=12)
    a = ap.parse_args()
    print(len(write_dataset_dir(a.root, a.sources, a.events)), "kaynak ->", a.root)
