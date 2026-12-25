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
  acoustic  (Y3) - sınıflandırıcı, akustik + ASR özellikleri
  context   (Y5) - sınıflandırıcı, akustik + ASR + bağlam özellikleri
                   (Y3/Y5: BARGE_IN_MODEL_DIR'deki ağaç modeli, modules/
                   tree_model.py + features.py; INTERRUPT yalnızca
                   interruption olasılığı modelin eşiğine ulaşınca. Model yoksa
                   ya da uyuşmuyorsa açılışta hata; başka stratejiye geçilmez.)
  never          - hiç kesmez (yalnızca yönergeli veri toplama için).

Tek başına çalıştırma:
    python modules/strategies.py
"""

import sys
import time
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


class ClassifierStrategy(BargeInStrategy):
    """Y3/Y5: snapshot -> features.extract -> ağaç modeli (lightgbm'siz).
    INTERRUPT yalnızca P(interruption) >= modelin eşiği; backchannel ve other
    IGNORE. Her pencerede last_details (olasılıklar, eşik, süreler) loglanır.

    Pencere modeli: nominal W'nin modeli; SPEECH_END ile erken karar
    verilirse (window_ms = gerçek kesim) beklenen pencerenin, yani kesimden
    büyük ya da eşit en küçük W'nin modeli."""

    feature_set = None

    def __init__(self, model_dir=None, variant: str = None, required_windows=None):
        from modules.tree_model import load_model_dir

        self.model_dir = Path(model_dir) if model_dir is not None else Path(SETTINGS.barge_in_model_dir)
        self.variant = variant or SETTINGS.barge_in_model_variant
        try:
            self.meta, self.models = load_model_dir(self.model_dir, self.feature_set, self.variant)
        except Exception as exc:
            raise RuntimeError(
                f"BARGE_IN_STRATEGY={self.name}: model yüklenemedi ({exc}). BARGE_IN_MODEL_DIR'i "
                f"(şu an {self.model_dir}) tools/train_classifier.py çıktısına ayarlayın."
            ) from exc
        required = required_windows if required_windows is not None else (SETTINGS.barge_in_decision_window_ms,)
        missing = [w for w in required if float(w) not in self.models]
        if missing:
            raise RuntimeError(
                f"BARGE_IN_STRATEGY={self.name}: {self.model_dir} içinde {missing} ms penceresi için model yok "
                f"(var: {sorted(self.models)})"
            )
        self.classes = list(self.meta.get("classes", ["backchannel", "interruption", "other"]))
        self.last_details = None
        self.warm_up()

    def warm_up(self) -> None:
        """Açılışta her pencere modelinden bir sahte tahmin: özellik ve
        tahmin yollarının ilk çağrı maliyeti (canlıda ilk kararda ~40 ms)
        konuşma sırasında değil burada ödenir. Durum tutmaz; kararları
        değiştirmez."""
        import numpy as np

        from modules.context import AssistantContext
        from modules.decision import DecisionEngine

        sr = SETTINGS.sample_rate
        engine = DecisionEngine(sr)
        rng = np.random.default_rng(0)
        step = sr // 50  # 20 ms
        for i in range(0, sr, step):
            t_ms = (i + step) * 1000.0 / sr
            level = 0.1 if t_ms > 200 else 0.001
            engine.push_audio((rng.standard_normal(step) * level).astype(np.float32), i / sr)
            engine.push_vad(t_ms, 0.9 if t_ms > 200 else 0.05)
        engine.begin(0, 200.0, 450.0)
        context = AssistantContext("Isınma cümlesi.", "Isınma", 1, 400.0, False, False)
        for w in sorted(self.models):
            self.on_window(engine.snapshot(min(w, 750.0), context))
        self.last_details = None

    def model_window(self, window_ms: float) -> float:
        if float(window_ms) in self.models:
            return float(window_ms)
        later = [w for w in sorted(self.models) if w >= window_ms]
        return later[0] if later else max(self.models)

    def on_window(self, snapshot) -> str:
        from modules.features import extract

        w = self.model_window(snapshot.window_ms)
        model, threshold, names = self.models[w]
        features = extract(snapshot)
        t0 = time.perf_counter()
        probs = model.predict_proba(features.vector(names)[None, :])[0]
        predict_ms = (time.perf_counter() - t0) * 1000.0
        p_int = float(probs[self.classes.index("interruption")])
        decision = INTERRUPT if p_int >= threshold else IGNORE
        self.last_details = {
            "model_window_ms": w,
            **{f"p_{c}": round(float(p), 6) for c, p in zip(self.classes, probs)},
            "threshold": threshold,
            "feature_ms": round(features.compute_ms, 3),
            "predict_ms": round(predict_ms, 3),
        }
        return decision

    def describe(self) -> dict:
        """session_start logu için."""
        return {
            "model_dir": str(self.model_dir),
            "model_variant": self.variant,
            "model_note": self.meta.get("note"),
            "model_thresholds": {f"{w:g}": thr for w, (_, thr, _) in sorted(self.models.items())},
        }


class AcousticStrategy(ClassifierStrategy):
    """Y3 -- bağlamsız sınıflandırıcı (akustik + ASR)."""

    name = "acoustic"
    feature_set = "y3"


class ContextStrategy(ClassifierStrategy):
    """Y5 -- bağlama duyarlı sınıflandırıcı (akustik + ASR + bağlam)."""

    name = "context"
    feature_set = "y5"


_STRATEGIES = {
    "vad_only": VadOnlyStrategy,
    "duration": DurationStrategy,
    "acoustic": AcousticStrategy,
    "context": ContextStrategy,
    "never": NeverStrategy,
}


def create_strategy(name: str = None, **model_kwargs) -> BargeInStrategy:
    """model_kwargs (model_dir, variant, required_windows) yalnızca Y3/Y5'e gider."""
    key = (name or SETTINGS.barge_in_strategy).strip().lower()
    try:
        cls = _STRATEGIES[key]
    except KeyError:
        raise ValueError(
            f"Bilinmeyen BARGE_IN_STRATEGY: {key!r}. Geçerli seçenekler: "
            f"{', '.join(_STRATEGIES)}"
        ) from None
    if issubclass(cls, ClassifierStrategy):
        return cls(**model_kwargs)
    return cls()


def main() -> None:
    strategy = create_strategy()
    print(f"Aktif strateji (BARGE_IN_STRATEGY): {strategy.name}")
    print(f"on_user_speech_start() -> {strategy.on_user_speech_start()}")
    print(f"on_partial('merhaba')  -> {strategy.on_partial('merhaba')}")
    print(f"on_user_speech_end()   -> {strategy.on_user_speech_end()}")


if __name__ == "__main__":
    main()
