"""
Karar motoru: asistan konuşurken başlayan bir kullanıcı konuşması için
onset_ms'ten itibaren sabit pencerelerde (varsayılan 300/500/750 ms)
DEĞİŞMEZ bir DecisionSnapshot üretir.

Controller'dan bağımsızdır: thread, saat okuma, donanım yoktur. Tüm zaman
ekseni SES AKIŞIDIR (audio_ms = akışın ilk örneğinden beri ms). Aynı kod
ileride kayıtlı WAV + JSONL üzerinde de çalışacak; bu yüzden ASR sonucu ve
asistan bağlamı dışarıdan verilir.

Sızıntı kuralı: bir pencerenin snapshot'ı yalnızca pencere sonuna
(onset_ms + window_ms) kadarki sesi, VAD olasılıklarını ve o pencere
değerlendirilmeden ÖNCE motora verilmiş ASR sonuçlarını içerir.

voiced_ms = eşiği aşan SON VAD penceresinin sonu - onset_ms. vad.in_speech
kullanılmaz: SPEECH_END ~500 ms sessizlik beklediği için kısa bir sesi
olduğundan uzun gösterir.

Tek başına çalıştırma (sentetik örnek):
    python modules/decision.py
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.context import EMPTY_CONTEXT, AssistantContext

TRIGGER_WINDOW = "window"
PRE_ONSET_MS = 500.0  # snapshot.pre_audio uzunluğu (gürültü tabanı)
TRIGGER_SPEECH_END = "speech_end"


@dataclass(frozen=True)
class AsrAttempt:
    """Karar için yapılan bir tiny transcribe denemesinin sonucu. at_ms:
    kullanılan sesin onset'e göre sonu (ör. 300 ya da 520)."""

    at_ms: float
    text: str
    no_speech_prob: float
    avg_logprob: float
    transcribe_ms: float
    started_s: float
    finished_s: float


@dataclass(frozen=True)
class DecisionSnapshot:
    window_ms: float  # onset'ten itibaren pencere uzunluğu
    onset_ms: float
    end_ms: float  # onset_ms + window_ms (ses akışı)
    audio: np.ndarray  # onset_ms..end_ms arası kullanıcı sesi (salt okunur)
    sample_rate: int
    vad_probs: tuple  # ((pencere_sonu_ms, olasılık), ...), onset < son <= end_ms
    voiced_ms: float
    asr: AsrAttempt | None
    asr_late: bool  # bu pencereye ait PLANLANMIŞ bir ASR denemesi hazır değildi
    context: AssistantContext
    trigger: str = TRIGGER_WINDOW  # "window" ya da "speech_end"
    # asr None ise nedeni: "late" (planlandı, pencere anında hazır değildi),
    # "not_scheduled" (karar verildiği için hiç planlanmadı), "not_due"
    # (pencereden önce bir ASR anı yok); asr varsa None.
    asr_reason: str | None = None
    # onset'ten ÖNCEKİ en fazla PRE_ONSET_MS ses (gürültü tabanı için; geçmiş
    # bilgi, sızıntı değil). Tampon/akış başında daha kısa olabilir.
    pre_audio: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))

    def summary(self) -> dict:
        """Log için kısa özet (ses ve olasılık dizisi hariç)."""
        probs = [p for _, p in self.vad_probs]
        return {
            "window_ms": round(self.window_ms, 1),
            "onset_ms": round(self.onset_ms, 1),
            "end_ms": round(self.end_ms, 1),
            "trigger": self.trigger,
            "audio_ms": round(len(self.audio) / self.sample_rate * 1000.0, 1),
            "n_vad": len(probs),
            "mean_prob": round(float(np.mean(probs)), 3) if probs else None,
            "voiced_ms": round(self.voiced_ms, 1),
            "asr_text": self.asr.text if self.asr else None,
            "asr_at_ms": self.asr.at_ms if self.asr else None,
            "asr_late": self.asr_late,
            "asr_reason": self.asr_reason,
            "context": self.context.summary(),
        }


class DecisionEngine:
    """Ses ve VAD olasılıklarını ses-akışı zamanında biriktirir; begin()
    ile başlayan bir konuşma için pencere snapshot'ları üretir.

    Kullanım (her mikrofon chunk'ında):
        engine.push_audio(chunk, arrival_s)
        for end_ms, p in vad.window_probs: engine.push_vad(end_ms, p)
        for w in engine.due_windows(): snap = engine.snapshot(w, context)
    """

    def __init__(
        self,
        sample_rate: int,
        windows_ms=(300, 500, 750),
        vad_threshold: float = 0.5,
        asr_at_ms=(300, 520),
        buffer_s: float = 10.0,
        lead_ms: float = 0.0,
    ):
        """lead_ms: pencere W, ses zamanı onset+W-lead_ms'e ulaşınca
        değerlendirilir (snapshot da o ana kadar kesilir); window_ms
        loglarda nominal W kalır, gerçek kesim end_ms'tir."""
        self.sample_rate = sample_rate
        self.lead_ms = float(lead_ms)
        self.windows_ms = tuple(sorted(float(w) for w in windows_ms))
        self.vad_threshold = vad_threshold
        self.asr_at_ms = tuple(sorted(float(a) for a in asr_at_ms))
        self._max_samples = int(buffer_s * sample_rate)

        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_start = 0  # tampondaki ilk örneğin mutlak indeksi
        self._total_samples = 0
        self._chunk_times = []  # [(chunk_sonu_ms, geliş_s)], tamponla birlikte kırpılır
        self._vad = []  # [(pencere_sonu_ms, olasılık)]

        self.onset_ms: float | None = None
        self.start_ms: float | None = None  # konuşmanın SPEECH_START anı (ses akışı)
        self.utt = None
        self._evaluated = set()
        self._asr = []  # motora verilme sırasıyla AsrAttempt'ler

    # --- akış ---------------------------------------------------------

    @property
    def audio_ms(self) -> float:
        return self._total_samples / self.sample_rate * 1000.0

    def push_audio(self, chunk: np.ndarray, arrival_s: float | None = None) -> None:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        self._buffer = np.concatenate([self._buffer, chunk])
        self._total_samples += len(chunk)
        if arrival_s is not None:
            self._chunk_times.append((self.audio_ms, arrival_s))
        excess = len(self._buffer) - self._max_samples
        if excess > 0:
            self._buffer = self._buffer[excess:]
            self._buffer_start += excess
            min_ms = self._buffer_start / self.sample_rate * 1000.0
            self._chunk_times = [(e, a) for e, a in self._chunk_times if e >= min_ms]
            self._vad = [(e, p) for e, p in self._vad if e >= min_ms]

    def push_vad(self, window_end_ms: float, probability: float) -> None:
        self._vad.append((float(window_end_ms), float(probability)))

    def audio_between(self, start_ms: float, end_ms: float) -> np.ndarray:
        """[start_ms, end_ms) arası ses (tampon ve akış sınırlarına kırpılır)."""
        start = max(int(round(start_ms * self.sample_rate / 1000.0)), self._buffer_start)
        end = min(int(round(end_ms * self.sample_rate / 1000.0)), self._total_samples)
        if end <= start:
            return np.zeros(0, dtype=np.float32)
        return self._buffer[start - self._buffer_start : end - self._buffer_start].copy()

    def audio_to_wall(self, ms: float) -> float | None:
        """Ses akışındaki bir anın duvar saati karşılığı: o anı içeren
        chunk'ın geliş zamanından (chunk sonu) geriye sayılır. Henüz
        gelmemiş bir an için None."""
        for end_ms, arrival_s in self._chunk_times:
            if end_ms >= ms:
                return arrival_s - (end_ms - ms) / 1000.0
        return None

    # --- konuşma ------------------------------------------------------

    @property
    def active(self) -> bool:
        return self.onset_ms is not None

    def begin(self, utt, onset_ms: float, start_ms: float | None = None) -> None:
        """start_ms: SPEECH_START'ın ses-akışı anı; kesimi bundan önceye
        düşen pencere SPEECH_START anında (o ana kadarki sesle) değerlendirilir."""
        self.utt = utt
        self.onset_ms = float(onset_ms)
        self.start_ms = float(start_ms) if start_ms is not None else None
        self._evaluated = set()
        self._asr = []
        self._scheduled = set()

    def end(self) -> None:
        self.utt = None
        self.onset_ms = None
        self.start_ms = None
        self._evaluated = set()
        self._asr = []
        self._scheduled = set()

    def mark_asr_scheduled(self, at_ms: float) -> None:
        """at_ms anı için bir ASR denemesi başlatıldı. Yalnızca planlanmış
        anlar asr_late sayılır; karar verildikten sonra planlanmayan anlar
        "not_scheduled" olur."""
        if self.active:
            self._scheduled.add(float(at_ms))

    def add_asr(self, attempt: AsrAttempt) -> None:
        """Bir ASR denemesi tamamlandı: bundan SONRA değerlendirilen
        pencereler onu kullanabilir."""
        if self.active:
            self._scheduled.add(float(attempt.at_ms))
            self._asr.append(attempt)

    def due_windows(self, upto_ms: float | None = None) -> list:
        """Sesi tamamen gelmiş ama henüz değerlendirilmemiş pencereler;
        upto_ms verilirse yalnızca sonu o ana (ses akışı) kadar olanlar."""
        if not self.active:
            return []
        limit = self.audio_ms if upto_ms is None else min(self.audio_ms, upto_ms)
        return [w for w in self.windows_ms if w not in self._evaluated and self.cut_ms(w) <= limit + 1e-6]

    def asr_eligible(self, at_ms: float, window_ms: float) -> bool:
        """at_ms'teki ASR denemesi W penceresine ait mi: kullandığı ses
        pencerenin GERÇEK kesimine (cut_ms, en fazla gelen ses) kadar mı.
        snapshot() ve controller'ın windows_in_time'ı aynı kuralı kullanır."""
        effective_ms = min(self.cut_ms(window_ms), self.audio_ms) - self.onset_ms
        return float(at_ms) <= effective_ms + 1e-6

    def cut_ms(self, window_ms: float) -> float:
        """W penceresinin gerçek kesim anı (ses akışı): onset+W-lead; bu
        SPEECH_START'tan önceye düşerse SPEECH_START anı."""
        cut = self.onset_ms + float(window_ms) - self.lead_ms
        if self.start_ms is not None:
            cut = max(cut, self.start_ms)
        return cut

    def pending_windows(self) -> list:
        if not self.active:
            return []
        return [w for w in self.windows_ms if w not in self._evaluated]

    def snapshot(
        self, window_ms: float, context: AssistantContext = EMPTY_CONTEXT, trigger: str = TRIGGER_WINDOW
    ) -> DecisionSnapshot:
        """window_ms penceresinin snapshot'ı; yalnızca kesim anına
        (cut_ms(window_ms), en fazla o ana kadar gelen ses) kadarki bilgiyi
        içerir. Pencere değerlendirilmiş olarak işaretlenir."""
        if not self.active:
            raise RuntimeError("snapshot() için önce begin() çağrılmalı")
        window_ms = float(window_ms)
        end_ms = min(self.cut_ms(window_ms), self.audio_ms)
        if trigger == TRIGGER_WINDOW:
            self._evaluated.add(window_ms)

        audio = self.audio_between(self.onset_ms, end_ms)
        audio.setflags(write=False)
        pre_audio = self.audio_between(self.onset_ms - PRE_ONSET_MS, self.onset_ms)
        pre_audio.setflags(write=False)
        probs = tuple((e, p) for e, p in self._vad if self.onset_ms < e <= end_ms + 1e-6)
        voiced = [e for e, p in probs if p >= self.vad_threshold]
        voiced_ms = (voiced[-1] - self.onset_ms) if voiced else 0.0

        effective_ms = end_ms - self.onset_ms
        # Yalnızca pencerenin duvar saati anında BİTMİŞ ASR denemeleri: ana
        # döngü pencereyi geç değerlendirse de sonradan biten sonuç sızmaz
        # (kayıtlı WAV/JSONL üzerinde tekrar oynatınca aynı sonuç çıkar).
        window_wall = self.audio_to_wall(end_ms)
        usable = [
            a
            for a in self._asr
            if self.asr_eligible(a.at_ms, window_ms) and (window_wall is None or a.finished_s <= window_wall)
        ]
        asr = max(usable, key=lambda a: a.at_ms) if usable else None
        if asr is not None:
            asr_reason = None
        elif any(self.asr_eligible(a, window_ms) for a in self._scheduled):
            asr_reason = "late"
        elif any(self.asr_eligible(a, window_ms) for a in self.asr_at_ms):
            asr_reason = "not_scheduled"
        else:
            asr_reason = "not_due"
        return DecisionSnapshot(
            window_ms=effective_ms if trigger == TRIGGER_SPEECH_END else window_ms,
            onset_ms=self.onset_ms,
            end_ms=end_ms,
            audio=audio,
            sample_rate=self.sample_rate,
            vad_probs=probs,
            voiced_ms=voiced_ms,
            asr=asr,
            asr_late=asr_reason == "late",
            context=context,
            trigger=trigger,
            asr_reason=asr_reason,
            pre_audio=pre_audio,
        )


def main() -> None:
    sr = 16000
    engine = DecisionEngine(sr)
    chunk_ms = 32
    for i in range(40):
        speech = 10 <= i < 23  # ~416 ms ses
        engine.push_audio(np.full(512, 0.1 if speech else 0.0, dtype=np.float32), arrival_s=i * chunk_ms / 1000)
        engine.push_vad((i + 1) * chunk_ms, 0.9 if speech else 0.05)
        if i == 18:
            engine.begin(utt=1, onset_ms=10 * chunk_ms)
        for w in engine.due_windows():
            print(engine.snapshot(w).summary())


if __name__ == "__main__":
    main()
