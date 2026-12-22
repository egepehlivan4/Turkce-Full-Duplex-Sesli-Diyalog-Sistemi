"""
Asistan bağlamı: kullanıcı araya girdiğinde asistanın ne söylemekte
olduğunu özetleyen SAF fonksiyonlar (thread, donanım, saat okuma yok).
Aynı kod canlı oturumda ve ileride kayıtlı WAV/JSONL üzerinde çalışır.

Zaman: çağıran tarafın verdiği t_s (perf_counter saniyesi ya da kayıttaki
eşdeğeri). Bağlam yalnızca t_s anına kadar bilinen bilgiyi kullanır.

Bilerek OLMAYAN özellik: "söylenen kelime / cümlenin toplam kelimesi"
oranı. Bizim TTS'imizde toplam kelime sayısı baştan bilinse de insan
konuşmasında bilinmez (gelecek bilgisidir); bu oranı özellik yapmak,
cümlenin bitmek üzere olup olmadığını -- yani etiketi -- sızdırır.
Söylenen kısmın TAHMİNİ (süreye orantılı) yalnızca metin olarak ve
söylenen kelime SAYISI olarak verilir.

Tek başına çalıştırma (örnekler):
    python modules/context.py
"""

import math
import re
from dataclasses import dataclass

# Soru kelimeleri (tam kelime eşleşmesi; "kimya", "nehir" gibi kelimeler
# yanlışlıkla eşleşmesin diye önek eşleşmesi YOK).
QUESTION_WORDS = frozenset(
    {
        "ne", "neden", "niye", "niçin", "nasıl", "nasılsın", "nasılsınız",
        "nerede", "nerde", "nereye", "nereden", "neresi", "nereli",
        "kim", "kimi", "kime", "kimin", "kimden", "kimle", "kiminle",
        "hangi", "hangisi", "hangisini", "kaç", "kaçta", "kaçıncı", "kaçar",
        "neler", "nesi", "neyi", "neye", "neyle", "nereyi",
    }
)

# Ayrı yazılan soru eki: mı/mi/mu/mü ve kişi/zaman ekli halleri
# (mısın, miyim, muydu, mısınız, miydiniz, mıymış, mıdır, miler ...).
_V = "[ıiuü]"
_QUESTION_PARTICLE_RE = re.compile(
    rf"^m{_V}("
    rf"y{_V}m|s{_V}n|y{_V}z|s{_V}n{_V}z|d{_V}r|l[ae]r"
    rf"|yd{_V}(m|n|k|n{_V}z|l[ae]r)?|ym{_V}ş|ys[ae]"
    rf")?$"
)
_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def turkish_lower(text: str) -> str:
    """Türkçe küçültme: "I" -> "ı", "İ" -> "i" (str.lower() bunları yanlış yapar)."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def is_question(text: str | None) -> bool:
    """Soru işareti, ayrı yazılan soru eki (mı/mi/mu/mü ve halleri) ya da
    bir soru kelimesi varsa True."""
    if not text:
        return False
    if "?" in text:
        return True
    for token in _TOKEN_RE.findall(turkish_lower(text)):
        if token in QUESTION_WORDS or _QUESTION_PARTICLE_RE.match(token):
            return True
    return False


@dataclass(frozen=True)
class PlaybackSegment:
    """Asistanın çaldığı bir cümle. end_s None ise (t_s'ye göre) hâlâ
    çalıyor; completed, cümlenin kesilmeden bittiğini gösterir ve yalnızca
    end_s <= t_s ise dikkate alınır."""

    text: str
    start_s: float
    duration_ms: float
    end_s: float | None = None
    completed: bool = False


@dataclass(frozen=True)
class AssistantContext:
    prev_sentence: str | None  # t_s'den önce tamamlanmış son cümle
    current_spoken: str  # o an çalan cümlenin şu ana kadar söylenen kısmı (tahmin)
    spoken_words: int  # current_spoken'daki kelime sayısı
    ms_since_sentence_start: float | None  # o an çalan cümle yoksa None
    prev_is_question: bool
    current_is_question: bool

    def summary(self) -> dict:
        return {
            "prev_sentence": self.prev_sentence,
            "current_spoken": self.current_spoken,
            "spoken_words": self.spoken_words,
            "ms_since_sentence_start": (
                None if self.ms_since_sentence_start is None else round(self.ms_since_sentence_start, 1)
            ),
            "prev_is_question": self.prev_is_question,
            "current_is_question": self.current_is_question,
        }


EMPTY_CONTEXT = AssistantContext(None, "", 0, None, False, False)


def spoken_prefix(text: str, elapsed_ms: float, duration_ms: float) -> str:
    """Cümlenin elapsed_ms'te söylenmiş kısmının tahmini: kelime sayısı
    süreyle orantılı varsayılır (aşağı yuvarlanır)."""
    words = text.split()
    if not words or duration_ms <= 0 or elapsed_ms <= 0:
        return ""
    fraction = min(1.0, elapsed_ms / duration_ms)
    return " ".join(words[: math.floor(len(words) * fraction)])


def build_context(segments, t_s: float) -> AssistantContext:
    """segments: PlaybackSegment listesi (başlangıç sırasıyla). Yalnızca
    t_s anına kadar bilinen bilgiyi kullanır."""
    current = None
    prev = None
    for seg in segments:
        if seg.start_s > t_s:
            continue
        ended_before = seg.end_s is not None and seg.end_s <= t_s
        if ended_before:
            if seg.completed:
                prev = seg
        else:
            current = seg

    prev_text = prev.text if prev is not None else None
    if current is None:
        return AssistantContext(prev_text, "", 0, None, is_question(prev_text), False)

    elapsed_ms = (t_s - current.start_s) * 1000.0
    spoken = spoken_prefix(current.text, elapsed_ms, current.duration_ms)
    return AssistantContext(
        prev_sentence=prev_text,
        current_spoken=spoken,
        spoken_words=len(spoken.split()),
        ms_since_sentence_start=elapsed_ms,
        prev_is_question=is_question(prev_text),
        current_is_question=is_question(spoken),
    )


def main() -> None:
    for text in ("Yarın gelecek misin?", "Saat kaçta açılıyor", "MISIR güzel.", "Bunu sen mi yaptın"):
        print(f"{text!r:30} is_question={is_question(text)}")
    segs = [
        PlaybackSegment("Merhaba, size nasıl yardımcı olabilirim?", 0.0, 2000.0, 2.0, True),
        PlaybackSegment("Randevunuz yarın saat onda.", 2.2, 1800.0),
    ]
    print(build_context(segs, 3.1).summary())


if __name__ == "__main__":
    main()
