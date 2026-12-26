"""
Bir oturumdaki, asistan konuşurken başlayan (onset fazı SPEAK) her
kullanıcı sesini dinletip etiket toplar.

- Örnekler: canlı logdaki SPEECH_START onset'leri; faz, replay ile aynı
  zaman çizelgesinden (tools/replay_session.py) bulunur.
- Her örnekte onset'in 3 sn öncesinden 2 sn sonrasına kadar iki kanal
  birlikte çalar (sol: mikrofon, sağ: asistan).
- KÖR ETİKETLEME: sistemin kararı gösterilmez. Sağ kanalda asistanın onset'ten
  sonra susması kararı ele vereceği için asistan sesi varsayılan olarak
  ONSET'TE kısılır (tüm örneklerde aynı); --full-right ile tamamı çalar
  (kararı duyurabilir).
- Etiket dosyası: results/labels/<oturum>_<ad>.csv. Her etiket hemen
  yazılır; yarıda kalırsa aynı komut kaldığı yerden devam eder.

Tuşlar (yazıp Enter):
    b  geri bildirim      s  söz kesme      d  diğer      x  belirsiz
    r  tekrar çal         g  geri al        q  çık (kaydedilir)

Çalıştırma:
    python tools/label_session.py 20261225_171548 --labeler ege
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import SETTINGS
import replay_session as rs

LABELS_DIR = SETTINGS.base_dir / "results" / "labels"
LABEL_KEYS = {"b": "backchannel", "s": "interruption", "d": "other", "x": "unclear"}
LABEL_NAMES_TR = {"backchannel": "geri bildirim", "interruption": "söz kesme", "other": "diğer", "unclear": "belirsiz"}
FIELDS = ["session", "utt", "onset_ms", "label", "labeler", "suspicious"]
PRE_S = 3.0
POST_S = 2.0
FADE_MS = 10.0  # sağ kanal kısılırken tık sesi olmasın


def label_path(out_dir: Path, session: str, labeler: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", labeler):
        raise ValueError("etiketleyici adı yalnızca harf, rakam, - ve _ içermeli")
    return Path(out_dir) / f"{session}_{labeler}.csv"


def read_labels(path: Path) -> list:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_labels(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)  # yarıda kesilirse eski dosya bozulmaz


def label_items(session: "rs.SessionData") -> list:
    """Etiketlenecek örnekler: [{utt, onset_ms}], zaman sırasıyla. Karar
    alanları bilerek taşınmaz."""
    return [{"utt": u["utt"], "onset_ms": u["onset_ms"]} for u in rs.speak_onsets(
        session.events, session.timeline, session.alignment
    )]


def clip(stereo: np.ndarray, sr: int, onset_index: int, pre_s=PRE_S, post_s=POST_S, full_right=False) -> np.ndarray:
    """[onset - pre, onset + post] stereo parça (float32; dosya dışı kısım
    sessizlik). full_right değilse sağ kanal onset'ten sonra kısılır."""
    pre, post = int(pre_s * sr), int(post_s * sr)
    # Dosya sınırında sessizlikle doldurulur: onset her parçada pre_s'de.
    out = np.zeros((pre + post, 2), dtype=np.float32)
    start, end = onset_index - pre, onset_index + post
    src_start, src_end = max(0, start), min(len(stereo), end)
    if src_end > src_start:
        out[src_start - start : src_end - start] = stereo[src_start:src_end].astype(np.float32) / 32767.0
    if not full_right:
        cut = pre
        fade = min(cut, int(FADE_MS * sr / 1000))
        if fade > 0:
            out[cut - fade : cut, 1] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        out[cut:, 1] = 0.0
    return out


def load_stereo(path: Path) -> tuple:
    left, right, sr = rs.load_wav(path)
    return np.stack([left, right], axis=1), sr


def play_sounddevice(audio: np.ndarray, sr: int) -> None:
    import sounddevice as sd

    sd.play(audio, sr)
    sd.wait()


def run_labeling(
    stem: Path,
    labeler: str,
    out_dir: Path = LABELS_DIR,
    ask=input,
    play=play_sounddevice,
    pre_s=PRE_S,
    post_s=POST_S,
    full_right=False,
) -> Path:
    session = rs.load_session(stem)
    stereo, sr = load_stereo(stem.with_suffix(".wav"))
    if not full_right:
        print("(asistan sesi her örnekte onset'te kısılır: kör etiketleme)")
    return label_loop(session.name, label_items(session), stereo, sr, label_path(out_dir, session.name, labeler),
                      labeler, ask, play, pre_s, post_s, full_right, session.alignment.offset_samples)


def label_loop(name: str, items: list, stereo: np.ndarray, sr: int, path: Path, labeler: str, ask=input,
               play=play_sounddevice, pre_s=PRE_S, post_s=POST_S, full_right=False, offset_samples: int = 0) -> Path:
    """Ortak etiketleme döngüsü (oturumlar ve data_pipeline adayları). items: [{utt, onset_ms}];
    karar ya da otomatik etiket ALINMAZ, gösterilmez (kör)."""
    rows = read_labels(path)
    done = {int(r["utt"]) for r in rows}
    print(f"{name}: {len(items)} örnek, {len(done)} etiketli -> {path}")
    i = next((k for k, it in enumerate(items) if it["utt"] not in done), len(items))
    while i < len(items):
        item = items[i]
        onset_index = offset_samples + int(round(item["onset_ms"] * sr / 1000.0))
        print(f"\n[{i + 1}/{len(items)}] kullanıcı sesi {item['onset_ms'] / 1000:.2f} sn")
        play(clip(stereo, sr, onset_index, pre_s, post_s, full_right), sr)
        while True:
            raw = ask("b=geri bildirim s=söz kesme d=diğer x=belirsiz (büyük harf B/S/D: emin değilim) "
                      "r=tekrar g=geri al q=çık > ").strip()
            key = raw.lower()
            if key in LABEL_KEYS:
                rows.append(
                    {
                        "session": name,
                        "utt": item["utt"],
                        "onset_ms": item["onset_ms"],
                        "label": LABEL_KEYS[key],
                        "labeler": labeler,
                        # büyük harf: etiket şüpheli (eğitimde düşük ağırlık, train_classifier --suspicious-weight)
                        "suspicious": 1 if raw.isupper() and key in ("b", "s", "d") else "",
                    }
                )
                write_labels(path, rows)
                print(f"  -> {LABEL_NAMES_TR[LABEL_KEYS[key]]}")
                done.add(item["utt"])
                i = next((k for k, it in enumerate(items) if it["utt"] not in done), len(items))
                break
            if key == "r":
                play(clip(stereo, sr, onset_index, pre_s, post_s, full_right), sr)
            elif key == "g":
                if not rows:
                    print("  geri alınacak etiket yok")
                    continue
                last = rows.pop()
                write_labels(path, rows)
                done.discard(int(last["utt"]))
                print(f"  geri alındı: {last['onset_ms']} ms")
                i = next(k for k, it in enumerate(items) if it["utt"] == int(last["utt"]))
                break
            elif key == "q":
                print(f"çıkıldı; {len(rows)}/{len(items)} etiketli. Aynı komutla devam edilir.")
                return path
            else:
                print("  geçersiz tuş")
    print(f"bitti: {len(rows)}/{len(items)} etiketli -> {path}")
    return path


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Asistan konuşurken başlayan kullanıcı seslerini kör etiketler.")
    p.add_argument("session", help="oturum adı (20261225_171548) ya da .jsonl/.wav yolu")
    p.add_argument("--labeler", required=True, help="etiketleyici adı (dosya adına girer)")
    p.add_argument("--pre", type=float, default=PRE_S, help="onset'ten önce (sn)")
    p.add_argument("--post", type=float, default=POST_S, help="onset'ten sonra (sn)")
    p.add_argument("--full-right", action="store_true", help="asistan sesini onset'ten sonra da çal (kararı duyurabilir)")
    p.add_argument("--out", type=Path, default=LABELS_DIR)
    args = p.parse_args(argv)
    run_labeling(rs.resolve_stem(args.session), args.labeler, args.out, pre_s=args.pre, post_s=args.post,
                 full_right=args.full_right)


if __name__ == "__main__":
    main()
