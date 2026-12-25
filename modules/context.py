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
    bir soru kelimesi varsa True. Ünlem kuran "ne" ("Ne yazık ki", "Ne
    güzel", "Ne kadar güzel") ve "ne ... ne" bağlacı soru sayılmaz."""
    if not text:
        return False
    if "?" in text:
        return True
    tokens = _TOKEN_RE.findall(turkish_lower(text))
    correlative_ne = tokens.count("ne") >= 2  # "ne ... ne (de)" bağlacı
    for i, token in enumerate(tokens):
        if _QUESTION_PARTICLE_RE.match(token):
            return True
        if token not in QUESTION_WORDS:
            continue
        if token == "ne" and (correlative_ne or _is_exclamatory_ne(tokens, i)):
            continue
        return True
    return False


# "ne"den sonra gelince ünlem kuran kelimeler: "Ne yazık ki", "Ne güzel",
# "Ne mutlu", "Ne kadar güzel" ... ("ne kadar sürer", "ne zaman" soru kalır).
_EXCLAMATORY_AFTER_NE = frozenset(
    {
        "yazık", "güzel", "hoş", "harika", "mutlu", "iyi", "şahane", "tatlı", "kötü", "acı",
        "şanslı", "talihsiz", "ayıp", "mükemmel", "büyük", "çok", "şaşırtıcı", "garip", "tuhaf",
    }
)


def _is_exclamatory_ne(tokens: list, i: int) -> bool:
    nxt = tokens[i + 1] if i + 1 < len(tokens) else None
    if nxt in _EXCLAMATORY_AFTER_NE:
        return True
    return nxt == "kadar" and i + 2 < len(tokens) and tokens[i + 2] in _EXCLAMATORY_AFTER_NE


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


# --- asistan zaman çizelgesi (Controller ve tools/replay_session.py ortak) ---
#
# turns:    [{"id", "start_s", "end_s"}]                      (end_s None: sürüyor)
# segments: [{"turn", "text", "start_s", "duration_ms", "end_s", "completed"}]
# Zamanlar aynı saatte (canlıda perf_counter, tekrarda log zamanı).

PHASE_LISTEN = "listen"  # asistan turu yok
PHASE_THINKING = "thinking"  # tur var ama henüz ses çalmadı -> her stratejide hemen iptal
PHASE_SPEAK = "speak"  # asistan sesi çalıyor ya da aynı turun iki cümlesi arasında


def assistant_phase_at(turns, segments, t: float) -> str:
    """t anında asistanın fazı: o an ses çalıyorsa ya da aynı turun iki
    cümlesi arasındaysa SPEAK; tur sürüyor ama henüz ses çalmadıysa
    THINKING; tur yoksa LISTEN."""
    for turn in reversed(turns):
        if turn["start_s"] <= t and (turn["end_s"] is None or t < turn["end_s"]):
            started = any(s["turn"] == turn["id"] and s["start_s"] <= t for s in segments)
            return PHASE_SPEAK if started else PHASE_THINKING
    turn_end = {turn["id"]: turn["end_s"] for turn in turns}
    for seg in segments:
        # Cümlenin bitişi henüz yazılmadıysa (kesilip wait() dönmeden ya da
        # worker hata verip hiç yazamadan) turun bitişi geçerli; yoksa cümle
        # sonsuza dek "çalıyor" sayılır.
        end_s = seg["end_s"] if seg["end_s"] is not None else turn_end.get(seg["turn"])
        if seg["start_s"] <= t and (end_s is None or t < end_s):
            return PHASE_SPEAK
    return PHASE_LISTEN


def context_at(turns, segments, t: float) -> AssistantContext:
    """t anına kadar bilinen asistan bağlamı. Yalnızca t anında süren
    asistan turunun cümleleri kullanılır: prev_sentence, AYNI turda
    tamamlanan önceki cümledir; turun ilk cümlesinde None (önceki turun
    sorusu, araya kullanıcı turu girdiği için taşınmaz)."""
    turn_end = {}
    active_turn = None
    for turn in turns:
        turn_end[turn["id"]] = turn["end_s"]
        if turn["start_s"] <= t and (turn["end_s"] is None or t < turn["end_s"]):
            active_turn = turn["id"]
    playback = []
    for s in segments:
        if active_turn is None or s["turn"] != active_turn:
            continue
        end_s = s["end_s"]
        if end_s is None and turn_end.get(s["turn"]) is not None:
            end_s = turn_end[s["turn"]]  # kesilen cümlenin sonu henüz yazılmadıysa
        playback.append(PlaybackSegment(s["text"], s["start_s"], s["duration_ms"], end_s, s["completed"]))
    return build_context(playback, t)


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
