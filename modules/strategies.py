"""
Barge-in stratejileri: asistan THINKING/SPEAK durumundayken kullanıcı
konuşmaya başlarsa, kesip kesmeyeceğimize bu sınıflar karar verir.

Hook'lar (her biri şu üç değerden birini döner):
  on_user_speech_start()  - konuşma, asistan sesi FİİLEN çalarken başladı
                            (SPEECH_START anında)
  on_window(snapshot)     - karar penceresi (modules/decision.py,
                            DecisionSnapshot; onset'ten 300/500/750 ms).
                            Tüm pencerelerde çağrılır ve loglanır; yalnızca
                            BARGE_IN_DECISION_WINDOW_MS penceresinin (ya da
                            pencere dolmadan SPEECH_END gelirse o anın)
                            kararı uygulanır ve orada yalnızca INTERRUPT ya
                            da IGNORE geçerlidir.
  on_partial(text), on_user_speech_end() - eski hook'lar; karar motoru
                            olmayan yollar için korunuyor.
Asistan sesi başlamadan önce (THINKING) başlayan konuşmada stratejiye
sorulmaz: her stratejide hemen iptal edilir.

Değerler:
    INTERRUPT - hemen kes (SpeakerOut durur, LLM iptal edilir, LISTEN'a geçilir)
    WAIT      - henüz karar verme, daha fazla bilgi (partial/konuşma sonu) bekle
    IGNORE    - bu konuşmayı kesinti sayma, asistan konuşmaya devam etsin

Stratejiler (config'teki BARGE_IN_STRATEGY ile seçilir):
  vad_only  (Y1) - SPEAK'te konuşma başlar başlamaz keser.
  duration  (Y2) - karar penceresinde voiced_ms >= BARGE_IN_MIN_DURATION_MS
                   ise keser, değilse yok sayar.
  never          - hiç kesmez (yalnızca yönergeli veri toplama için).

Tek başına çalıştırma:
    python modules/strategies.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SETTINGS

INTERRUPT = "INTERRUPT"
WAIT = "WAIT"
IGNORE = "IGNORE"


class BargeInStrategy:
    """Alt sınıflar bu üç metottan ilgili olanı override eder.
    Override edilmeyenler varsayılan olarak WAIT döner (karar erteleme)."""

    name = "base"

    def on_user_speech_start(self) -> str:
        return WAIT

    def on_window(self, snapshot) -> str:
        return WAIT

    def on_partial(self, text: str) -> str:
        return WAIT

    def on_user_speech_end(self) -> str:
        return WAIT


class VadOnlyStrategy(BargeInStrategy):
    """En basit strateji: kullanıcı konuşmaya başladığı an kes."""

    name = "vad_only"

    def on_user_speech_start(self) -> str:
        return INTERRUPT


class DurationStrategy(BargeInStrategy):
    """Y2 -- süre eşiği: karar penceresinde kullanıcının sesli süresi
    (snapshot.voiced_ms, eşiği aşan son VAD penceresinin sonu - onset)
    BARGE_IN_MIN_DURATION_MS'e ulaştıysa INTERRUPT, değilse IGNORE.
    Kısa bir "dur"u kaçırması beklenen zayıflığıdır (kelime kuralı yok)."""

    name = "duration"

    def __init__(self, min_duration_ms: float = None):
        self.min_duration_ms = (
            float(min_duration_ms) if min_duration_ms is not None else float(SETTINGS.barge_in_min_duration_ms)
        )

    def on_window(self, snapshot) -> str:
        return INTERRUPT if snapshot.voiced_ms >= self.min_duration_ms else IGNORE


class NeverStrategy(BargeInStrategy):
    """Veri toplama (tools/collect_session.py): asistan HİÇ susmaz; her
    karar penceresinde IGNORE. Araştırma yöntemi DEĞİLDİR."""

    name = "never"

    def on_window(self, snapshot) -> str:
        return IGNORE


_STRATEGIES = {
    "vad_only": VadOnlyStrategy,
    "duration": DurationStrategy,
    "never": NeverStrategy,
}


def create_strategy(name: str = None) -> BargeInStrategy:
    key = (name or SETTINGS.barge_in_strategy).strip().lower()
    try:
        cls = _STRATEGIES[key]
    except KeyError:
        raise ValueError(
            f"Bilinmeyen BARGE_IN_STRATEGY: {key!r}. Geçerli seçenekler: "
            f"{', '.join(_STRATEGIES)}"
        ) from None
    return cls()


def main() -> None:
    strategy = create_strategy()
    print(f"Aktif strateji (BARGE_IN_STRATEGY): {strategy.name}")
    print(f"on_user_speech_start() -> {strategy.on_user_speech_start()}")
    print(f"on_partial('merhaba')  -> {strategy.on_partial('merhaba')}")
    print(f"on_user_speech_end()   -> {strategy.on_user_speech_end()}")


if __name__ == "__main__":
    main()
