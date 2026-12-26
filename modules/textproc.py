"""Metin işlemleri (saf fonksiyonlar; canlı, tekrar ve eğitim aynı koddan geçer).

- strip_stage_notes: LLM çıktısındaki köşeli/normal parantez içi sahne notları
  ("[kesildi]", "(gülümser)") temizlenir; harf kalmazsa cümle seslendirilmez.
- played_part: kesilen cümlenin yalnızca GERÇEKTEN çalınan kısmı (played_ms
  oranıyla, kelime sınırında) + "…"; LLM geçmişine hiçbir işaret yazılmaz.
- collapse_repeats: tiny'nin tekrarlı üretimi ("Hıhıhıhı...", "hı hı hı hı")
  -> "hı hı". YALNIZCA özellik çıkarımında kullanılır (features._asr: canlı,
  replay, eğitim aynı yol); ham metin logda ve CSV'lerde kalır. Gülme/öksürük de
  böyle yazılabildiği için tekrar tek başına karar vermez; `asr_repeat` özelliği.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.context import turkish_lower  # noqa: E402  (context textproc'u içe aktarmaz)

_STAGE = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_SPACES = re.compile(r"\s+")
_LETTER = re.compile(r"[^\W\d_]")
ELLIPSIS = "…"
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
REPEAT_MIN = 3  # en az bu kadar tekrar "tekrarlı üretim" sayılır ("baba", "dede" gibi ikililer değil)
REPEAT_UNIT_MAX = 3  # tekrarlanan birimin en fazla harf sayısı ("hı", "ha", "hmm" değil)


def strip_stage_notes(text: str) -> str:
    """Parantez içi notları siler; harf kalmazsa "" döner."""
    out = _SPACES.sub(" ", _STAGE.sub(" ", text or "")).strip()
    out = re.sub(r"\s+([,.!?;:…])", r"\1", out)
    return out if _LETTER.search(out) else ""


def played_part(sentence: str, played_ms: float, duration_ms: float) -> str:
    """Cümlenin çalınan kısmı: karakter oranı played_ms/duration_ms, son tam
    kelimeye kadar; sonuna "…". Hiç kelime çalınmadıysa ""."""
    text = (sentence or "").strip()
    if not text or not duration_ms or duration_ms <= 0:
        return ""
    ratio = max(0.0, min(1.0, played_ms / duration_ms))
    if ratio >= 1.0:
        return text
    cut = int(len(text) * ratio)
    # kelime sınırı: kesim kelimenin ortasındaysa o kelime çalınmamış sayılır
    if cut < len(text) and (text[cut].isalnum() or text[cut] in "'’-"):  # kelimenin ortası
        cut = text.rfind(" ", 0, cut + 1)
    part = text[: max(cut, 0)].rstrip(" ,;:")
    if not _LETTER.search(part):
        return ""
    return part + ELLIPSIS


def _repeat_unit(word: str) -> str | None:
    """word = birim * k (+ birimin başı, token sınırında yarım kalan kuyruk), k >= REPEAT_MIN."""
    for n in range(1, REPEAT_UNIT_MAX + 1):
        unit = word[:n]
        k = len(word) // n
        if k >= REPEAT_MIN and word == (unit * (k + 1))[: len(word)]:
            return unit
    return None


def collapse_repeats(text: str) -> tuple[str, bool]:
    """Küçük harfli kelimeler; tekrarlı kelime içi birim ve 3+ aynı kelime dizisi
    iki kopyaya iner. (normalleştirilmiş metin, tekrar bulundu mu)."""
    words, repeated = [], False
    for w in _WORD.findall(turkish_lower(text or "")):
        unit = _repeat_unit(w)
        if unit is not None:
            words.extend((unit, unit))
            repeated = True
        else:
            words.append(w)
    out = []
    for w in words:
        if len(out) >= 2 and out[-1] == w and out[-2] == w:
            repeated = True
            continue
        out.append(w)
    return " ".join(out), repeated


if __name__ == "__main__":
    print(collapse_repeats("Hıhıhıhıhıhıhıhıh"))
    print(strip_stage_notes("[kesildi]") or "(boş: seslendirilmez)")
    print(played_part("Adresimiz Örnek Mahallesi, Ankara'dır.", 1500.0, 3000.0))
