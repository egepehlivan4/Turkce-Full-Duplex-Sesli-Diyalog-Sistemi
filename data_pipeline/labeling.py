"""Elle etiketleme (mevcut araç: tools/label_session.label_loop) ve iki etiketleyici uyumu.

- KÖR: etiketleyiciye otomatik etiket, bulut etiketi ya da şüpheli işareti gösterilmez;
  bu modül labels_auto.json'u OKUMAZ. Örnek sırası adayların zaman sırasıdır.
- Her örnekte onset'in 3 sn öncesinden 2 sn sonrasına (iki kanala aynı karışık ses).
  Etiket konuşmanın sonucuna göre değil dinleyicinin niyetine ve bağlama göre verilir;
  karar verilemeyen "x" (belirsiz) değerlendirme dışı.
- Çıktı data/labels/<kaynak>_<etiketleyici>.csv (label_session biçimi); yarıda kalırsa devam.
- kappa: iki etiketleyicinin ortak örneklerinde Cohen kappa (tools/evaluate.cohen_kappa);
  en az MIN_KAPPA_N örnek gerekir, azsa eksik yazılır.
"""

import sys
from pathlib import Path

import numpy as np

from data_pipeline import audio as au
from data_pipeline.common import SR, data_dir, read_csv, read_json, write_json
from data_pipeline.steps import paths

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import evaluate as ev  # noqa: E402

MIN_KAPPA_N = 100


def items_for(root: Path, sid: str, only_ids=None) -> list:
    cands = read_json(paths(root, sid)["cands"])["candidates"]
    return [{"utt": c["cand_id"], "onset_ms": c["onset_s"] * 1000.0} for c in cands
            if only_ids is None or c["cand_id"] in only_ids]


def label_source(root: Path, sid: str, labeler: str, only_ids=None, ask=input, play=None) -> Path:
    import label_session as ls  # mevcut araç

    mono = au.read_wav16k(paths(root, sid)["audio"])
    stereo = (np.stack([mono, mono], axis=1) * 32767.0).astype(np.int16)  # label_session clip() int16 bekler
    out = ls.label_path(data_dir(root) / "labels", sid, labeler)
    return ls.label_loop(sid, items_for(root, sid, only_ids), stereo, SR, out, labeler, ask=ask,
                         play=play or ls.play_sounddevice, full_right=True)


def kappa(root: Path, a: str, b: str) -> dict:
    labels = {}
    for f in sorted((data_dir(root) / "labels").glob(f"*_{a}.csv")) + sorted((data_dir(root) / "labels").glob(f"*_{b}.csv")):
        for r in read_csv(f):
            # (kaynak, onset): aday numarası yeniden üretimde değişse de aynı olay eşleşir
            labels.setdefault((r["session"], round(float(r["onset_ms"]))), {})[r["labeler"]] = r["label"]
    common = sorted(k for k, v in labels.items() if a in v and b in v)
    k = ev.cohen_kappa([labels[x][a] for x in common], [labels[x][b] for x in common])
    agree = sum(labels[x][a] == labels[x][b] for x in common)
    res = {"labelers": [a, b], "n": len(common), "kappa": None if k is None else round(k, 4), "agree": agree,
           "enough": len(common) >= MIN_KAPPA_N, "missing": max(0, MIN_KAPPA_N - len(common)),
           "disagreements": [{"source_id": s, "onset_ms": u, a: labels[(s, u)][a], b: labels[(s, u)][b]}
                             for s, u in common if labels[(s, u)][a] != labels[(s, u)][b]]}
    write_json(data_dir(root) / "labels" / f"kappa_{a}_{b}.json", res)
    return res
