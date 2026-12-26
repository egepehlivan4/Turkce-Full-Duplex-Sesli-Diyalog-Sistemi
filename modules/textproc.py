"""Metin işlemleri (saf fonksiyonlar; canlı, tekrar ve eğitim aynı koddan geçer).

- strip_stage_notes: LLM çıktısındaki köşeli/normal parantez içi sahne notları
  ("[kesildi]", "(gülümser)") temizlenir; harf kalmazsa cümle seslendirilmez.
- played_part: kesilen cümlenin yalnızca GERÇEKTEN çalınan kısmı (played_ms
  oranıyla, kelime sınırında) + "…"; LLM geçmişine hiçbir işaret yazılmaz.
"""

import re

_STAGE = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_SPACES = re.compile(r"\s+")
_LETTER = re.compile(r"[^\W\d_]")
ELLIPSIS = "…"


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


if __name__ == "__main__":
    print(strip_stage_notes("[kesildi]") or "(boş: seslendirilmez)")
    print(played_part("Adresimiz Örnek Mahallesi, Ankara'dır.", 1500.0, 3000.0))
