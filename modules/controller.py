"""
Controller: mikrofon -> VAD -> StreamingASR -> LLM -> TTS -> hoparlör
hattını bir durum makinesiyle (LISTEN/THINKING/SPEAK) birleştirir ve
barge-in (kesinti) stratejisini uygular.

Mimari (büyük bir asyncio dönüşümü YOK, mevcut thread tabanlı modüller
kullanılıyor):
  - ANA thread (run()): mikrofon okur, VAD'a besler, StreamingASR'a
    besler (pre-roll dahil, state'ten BAĞIMSIZ). VAD olaylarına göre
    THINKING'e geçişi ve kesintide LISTEN'ı ana thread yapar; worker
    yalnızca kendi turunda SPEAK'e ve tur sonunda LISTEN'a geçirir (iptal
    edilmediyse, _playback_lock altında). state bir Lock ile korunur.
  - WORKER thread (_response_worker, her turda yeniden oluşturulur):
    final ASR -> LLM.stream_sentences -> her cümle için TTS.synthesize ->
    SpeakerOut.play/wait. HER cümle için kendi cancel_event'ini kontrol
    eder (iptal edilebilir worker).

SPEECH_END'de ana thread BLOKLANMAZ: StreamingASR.close_utterance()
sesi kopyalayıp konuşmayı kapatır, state hemen THINKING olur ve yeni
worker başlatılır. Worker sırasıyla: önceki worker'ı join eder (aynı
anda iki worker LLM/TTS/SpeakerOut kullanmasın, geçmiş sırası
bozulmasın), final ASR'ı yapar (transcribe_final), metin boşsa LISTEN'a
döner, değilse LLM -> TTS -> SpeakerOut.

Barge-in: THINKING/SPEAK sırasında SPEECH_START gelirse strateji
sorulur. INTERRUPT ise: worker'ın cancel_event'i set edilip
SpeakerOut.stop() çağrılır (ikisi, worker'daki iptal kontrolü +
play() ile aynı kilit altında), LLM.cancel(), state hemen LISTEN'a
döner (worker BEKLENMEZ). IGNORE ise konuşma bitene kadar stratejiye
tekrar sorulmaz ve konuşma atılır; WAIT'te kalan konuşma, asistan bu
arada susarsa normal tur olur.

Konuşma geçmişine yalnızca GERÇEKTEN çalınan kısım eklenir: kesilen
cümlenin yalnızca çalınan kelimeleri + "…" (modules/textproc.played_part).
Geçmişte hiçbir işaret yok (LLM taklit edip "[kesildi]" seslendirmişti,
20261226_165210); kesilme bilgisi yalnızca logda (tts_end, turn_end).
LLM çıktısındaki parantez içi sahne notları seslendirilmez.

Oturum ses kaydı (SessionRecorder): mikrofon (sol kanal) ve hoparlöre
giden ses (sağ kanal, asistan) aynı perf_counter() eksenine göre
hizalanıp oturum sonunda tek bir stereo WAV'a yazılır -- bkz.
SessionRecorder docstring'i için hizalama açıklaması.

Tek başına çalıştırma (canlı diyalog):
    python modules/controller.py
"""

import json
import math
import queue
import statistics
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SETTINGS
from modules.textproc import played_part, strip_stage_notes
from modules.asr import StreamingASR
from modules.audio_io import MicStream, SpeakerOut
from modules.context import (
    PHASE_LISTEN,
    PHASE_SPEAK,
    PHASE_THINKING,
    assistant_phase_at,
    context_at,
)
from modules.decision import TRIGGER_SPEECH_END, TRIGGER_WINDOW, AsrAttempt, DecisionEngine
from modules.llm import LLM
from modules.strategies import IGNORE, INTERRUPT, create_strategy
from modules.tts import TTS
from modules.vad import VAD

LISTEN = "LISTEN"
THINKING = "THINKING"
SPEAK = "SPEAK"

# Aktif kullanıcı konuşmasının (SPEECH_START..SPEECH_END) modu:
UTT_TURN = "turn"  # bitince normal kullanıcı turu olur
UTT_PENDING = "pending"  # asistan konuşurken başladı, strateji henüz WAIT
UTT_IGNORED = "ignored"  # strateji IGNORE dedi: bitince atılır, bir daha sorulmaz

# Konuşmanın ONSET anında asistanın fazı (durum değişkeninden değil, fiilen
# çalan sesten belirlenir; SPEECH_START onset'ten ~290-320 ms sonra gelir):
# PHASE_LISTEN / PHASE_THINKING / PHASE_SPEAK: modules/context.py (tekrar
# oynatma aracıyla ortak).


class _CancelEvent(threading.Event):
    """Worker'ın iptal bayrağı + iptalin nedeni ("user" = kullanıcı
    kesintisi, "shutdown" = Ctrl+C). İlk neden korunur."""

    def __init__(self):
        super().__init__()
        self.reason: str | None = None

    def cancel(self, reason: str) -> None:
        if not self.is_set():
            self.reason = reason
        self.set()


def read_git_commit(repo_dir: Path) -> str | None:
    """Repo'nun HEAD commit'i; .git dosyalarından okunur (git komutu
    gerekmez, Windows'ta da çalışır). Bulunamazsa None."""
    git_dir = Path(repo_dir) / ".git"
    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head or None
        ref = head[len("ref:") :].strip()
        ref_file = git_dir / Path(*ref.split("/"))
        if ref_file.exists():
            return ref_file.read_text(encoding="utf-8").strip() or None
        packed = git_dir / "packed-refs"
        if packed.exists():
            for line in packed.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref:
                    return parts[0]
    except OSError:
        return None
    return None


def log_session_start(logger, recorder, strategy_name: str, mic, speaker, vad, chunk_samples, **extra) -> None:
    """Tekrar oynatma (tools/replay_session.py) ve analiz için oturumun
    ayarları ve ses/log hizası; ilk mikrofon chunk'ından SONRA çağrılmalı
    (mikrofonun WAV içindeki ofseti ancak o zaman bilinir). Eski loglarda bu
    alanlar yoktur; araçlar varsayılanlara düşer."""
    offset = recorder.mic_offset_samples()
    logger.log(
        "session_start",
        strategy=strategy_name,
        # Stream gecikmeleri: onset (mikrofon callback zamanı) ile asistan
        # sesi (hoparlör callback zamanı) karşılaştırması bunları içermez.
        input_latency_s=getattr(mic, "latency_s", None),
        output_latency_s=getattr(speaker, "latency_s", None),
        sample_rate=mic.sample_rate,
        chunk_samples=chunk_samples,
        decision_windows_ms=list(SETTINGS.decision_windows_ms),
        barge_in_decision_window_ms=SETTINGS.barge_in_decision_window_ms,
        barge_in_decision_lead_ms=SETTINGS.barge_in_decision_lead_ms,
        decision_asr_at_ms=list(SETTINGS.decision_asr_at_ms),
        decision_asr_preroll_ms=SETTINGS.decision_asr_preroll_ms,
        barge_in_min_duration_ms=SETTINGS.barge_in_min_duration_ms,
        vad={
            "threshold": getattr(vad, "threshold", SETTINGS.vad_threshold),
            "min_speech_ms": getattr(vad, "min_speech_ms", SETTINGS.vad_min_speech_ms),
            "min_silence_ms": getattr(vad, "min_silence_ms", SETTINGS.vad_min_silence_ms),
        },
        asr={
            "final_model": SETTINGS.asr_model_size,
            "partial_model": SETTINGS.asr_partial_model,
            "device": SETTINGS.asr_device,
            "compute_type": SETTINGS.asr_compute_type,
            "language": SETTINGS.asr_language,
            "partial_interval_ms": SETTINGS.asr_partial_interval_ms,
            "preroll_ms": SETTINGS.asr_preroll_ms,
        },
        git_commit=read_git_commit(SETTINGS.base_dir),
        # Ses/log hizası: mikrofonun ilk örneği WAV sol kanalında bu
        # indekste; WAV'ın 0. örneği log zamanında wav_epoch_offset_s'de.
        mic_wav_offset_samples=offset,
        mic_wav_offset_s=offset / recorder.sample_rate if offset is not None else None,
        wav_epoch_offset_s=round(recorder.session_start - logger.start, 6),
        **extra,
    )


def wait_sound_start(speaker, play_call_time: float, logger=None) -> float:
    """play() çağrıldıktan sonra sesin ses callback thread'inde FİİLEN
    başladığı anı (last_sound_at) bekler -- hem yanıt gecikmesi ölçümü hem
    de oturum kaydındaki hizalama için kullanılır."""
    deadline = play_call_time + 0.5
    while (speaker.last_sound_at is None or speaker.last_sound_at < play_call_time) and time.perf_counter() < deadline:
        time.sleep(0.001)
    sound_at = speaker.last_sound_at
    if sound_at is not None and sound_at >= play_call_time:
        return sound_at
    # 0.5 sn'de ses başlamadı: last_sound_at (varsa) ÖNCEKİ bir cümleye ait;
    # onu kullanmak cümleyi geçmişe yerleştirir ve bu turdaki onset'leri
    # yanlışlıkla SPEAK saydırır. Sesin en erken başlayabileceği an: şimdi.
    now = time.perf_counter()
    if logger is not None:
        logger.log("sound_start_timeout", waited_ms=(now - play_call_time) * 1000)
    return now


def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Basit lineer interpolasyonla yeniden örnekleme (ek bağımlılık
    gerektirmez; modules/asr.py ve modules/audio_io.py'deki kopyalarla
    aynı -- bu modüller kendi kendine yeterli kalsın diye paylaşılmıyor)."""
    audio = np.asarray(audio, dtype=np.float32)
    if orig_sr == target_sr or len(audio) == 0:
        return audio
    duration = len(audio) / orig_sr
    target_len = int(round(duration * target_sr))
    orig_times = np.linspace(0.0, duration, num=len(audio), endpoint=False)
    target_times = np.linspace(0.0, duration, num=target_len, endpoint=False)
    return np.interp(target_times, orig_times, audio).astype(np.float32)


def _write_stereo_wav(path, left: np.ndarray, right: np.ndarray, sample_rate: int) -> None:
    """İki mono float32 [-1, 1] kanalı interleave edip 16-bit PCM
    stereo WAV olarak yazar (stdlib wave, ek bağımlılık yok). path: yol ya
    da yazılabilir ikili dosya nesnesi (ör. BytesIO, şifreli kayıt için)."""
    n = max(len(left), len(right))
    left = np.pad(left, (0, n - len(left)))
    right = np.pad(right, (0, n - len(right)))
    stereo = np.clip(np.stack([left, right], axis=1), -1.0, 1.0)
    pcm16 = (stereo * 32767.0).astype(np.int16)
    with wave.open(str(path) if isinstance(path, (str, Path)) else path, "wb") as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())


class SessionRecorder:
    """Oturumun mikrofon (sol kanal) ve hoparlöre giden (sağ kanal,
    asistan) seslerini tek bir stereo WAV'da birleştirir.

    Hizalama: sol kanal, mikrofon chunk'larının VARIŞ SIRASINA göre art
    arda eklenmesiyle oluşur -- mikrofon akışı sürekli/boşluksuz
    olduğu için bu, oturum başlangıcından itibaren geçen gerçek süreyi
    doğru yansıtır (örnek sayısı / örnekleme hızı = zaman). Sağ kanal
    için her cümlenin SpeakerOut'ta GERÇEKTEN çalmaya başladığı an
    (last_sound_at; ses callback thread'i tarafından yazılır, bkz.
    Controller._poll_actual_sound_start) ile aynı oturum başlangıcı
    (__init__'te alınan perf_counter()) arasındaki fark örnek indeksine
    çevrilip ses o noktaya yerleştirilir. İki kanal da AYNI
    perf_counter() epoğuna bağlı olduğu için ±1 ses bloğu (chunk_ms,
    varsayılan 20 ms) hassasiyetinde hizalanmış olur -- hedeflenen
    ±20 ms budur.

    Ses callback'lerinde İŞ YAPILMAZ: add_mic_chunk/add_speaker_audio
    sadece listeye ekler (append); resample/karıştırma/WAV yazma hep
    oturum sonunda save() içinde yapılır.

    Sol kanal başlangıç ofseti: __init__'teki t0 ile ilk mikrofon
    parçasının FİİLEN geldiği an arasında (model yükleme/ısınma süresi
    yüzünden) saniyeler mertebesinde boşluk olabilir. Bu boşluk
    kaydedilmezse sol kanal o kadar ERKEN kaymış olur (sağ kanal zaten
    play anına göre offsetlendiği için bu sorunu yaşamaz). Bunu telafi
    etmek için ilk parçanın varış zamanı tutulur; save() sol kanalın
    başına (varış_zamanı - t0 - ilk_parça_süresi) kadar sessizlik ekler,
    sonraki parçalar yine art arda (boşluksuz) eklenir.

    Kesinti: mark_interrupt(), SpeakerOut'un fiilen sustuğu anı bildirir.
    Bir cümlenin audio'su add_speaker_audio() ile TAMAMI kaydedilmiş
    olsa bile (worker kesintiyi o anda henüz fark etmemiş olabilir),
    save() o cümlenin oynatma penceresine denk gelen bir kesinti varsa
    sesi tam o noktada keser -- kayıt gerçekten DUYULAN sesi yansıtsın
    diye. (Konuşma geçmişine yalnızca çalınan kısmın yazılması bundan
    bağımsız, ayrı bir mekanizma.)"""

    def __init__(self, sample_rate: int = None):
        self.sample_rate = sample_rate or SETTINGS.sample_rate
        self._session_start = time.perf_counter()
        self._first_mic_arrival = None  # ilk add_mic_chunk() çağrısının perf_counter() anı
        self._first_mic_samples = 0  # ilk parçanın (yeniden örneklenmiş) uzunluğu
        self._mic_chunks = []  # [(np.ndarray, sample_rate), ...] varış sırasına göre
        self._speaker_events = []  # [(offset_s, np.ndarray, sample_rate), ...]
        self._interrupts = []  # [offset_s, ...]
        self._lock = threading.Lock()

    def add_mic_chunk(self, chunk: np.ndarray, sample_rate: int) -> None:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        with self._lock:
            if self._first_mic_arrival is None:
                # Önce uzunluk, sonra varış: ui_view kilitsiz okur (varış -> uzunluk).
                arrival = time.perf_counter()
                self._first_mic_samples = int(round(len(chunk) * self.sample_rate / sample_rate))
                self._first_mic_arrival = arrival
            self._mic_chunks.append((chunk, sample_rate))

    @property
    def session_start(self) -> float:
        """WAV'ın 0. örneğinin perf_counter karşılığı."""
        return self._session_start

    def mic_offset_samples(self) -> int | None:
        """Mikrofonun ilk örneğinin WAV sol kanalındaki indeksi (başa
        eklenen sessizlik dolgusu); ilk chunk gelmeden None. save() aynı
        değeri kullanır."""
        with self._lock:
            first_arrival, first_samples = self._first_mic_arrival, self._first_mic_samples
        return self._offset_samples(first_arrival, first_samples)

    def _offset_samples(self, first_arrival, first_samples) -> int | None:
        if first_arrival is None:
            return None
        silence_s = (first_arrival - self._session_start) - first_samples / self.sample_rate
        return max(0, int(round(silence_s * self.sample_rate)))

    def ui_view(self, mic_from: int) -> tuple:
        """Arayüzün ses seviyesi göstergesi için KİLİTSİZ okuma: (mikrofon
        başlangıç ofseti (örnek; henüz yoksa None), mic_from'dan sonraki mikrofon
        parçaları, hoparlör olayları, kesinti anları). Listelere yalnızca eklenir,
        ilk varış alanları bir kez yazılır; CPython'da dilim/kopya alma atomiktir.
        Kilit alınmaz ki ana (karar) thread'i add_mic_chunk'ta hiç beklemesin."""
        first_arrival = self._first_mic_arrival  # önce varış: uzunluk ondan ÖNCE yazılır
        offset = self._offset_samples(first_arrival, self._first_mic_samples)
        if offset is None:
            return None, [], [], []
        return offset, self._mic_chunks[mic_from:], self._speaker_events[:], self._interrupts[:]

    def add_speaker_audio(self, played_at: float, audio: np.ndarray, sample_rate: int) -> None:
        offset_s = played_at - self._session_start
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        with self._lock:
            self._speaker_events.append((offset_s, audio, sample_rate))

    def mark_interrupt(self, interrupted_at: float) -> None:
        offset_s = interrupted_at - self._session_start
        with self._lock:
            self._interrupts.append(offset_s)

    def save(self, path: Path) -> None:
        left, right = self.render()
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_stereo_wav(path, left, right, self.sample_rate)

    def wav_bytes(self) -> bytes:
        """save() ile aynı WAV, bellekte (şifreli kayıt için; diske açık yazılmaz)."""
        import io

        left, right = self.render()
        buf = io.BytesIO()
        _write_stereo_wav(buf, left, right, self.sample_rate)
        return buf.getvalue()

    def render(self) -> tuple:
        """(sol, sağ) float32 kanallar: kaydın o ana kadarki hâli."""
        with self._lock:
            mic_chunks = list(self._mic_chunks)
            speaker_events = list(self._speaker_events)
            interrupts = sorted(self._interrupts)
            first_mic_arrival = self._first_mic_arrival

        left_parts = [_resample(chunk, sr, self.sample_rate) for chunk, sr in mic_chunks]

        silence_samples = self.mic_offset_samples()
        if left_parts and silence_samples is not None:
            left_parts.insert(0, np.zeros(silence_samples, dtype=np.float32))

        left = np.concatenate(left_parts) if left_parts else np.zeros(0, dtype=np.float32)

        right = np.zeros(len(left), dtype=np.float32)
        for offset_s, audio, sr in speaker_events:
            audio_16k = _resample(audio, sr, self.sample_rate)

            # Bu cümle çalarken bir kesinti olduysa, kayıtta da tam o
            # anda kes -- gerçekte duyulmayan ses kayıtta görünmesin.
            natural_end_s = offset_s + len(audio_16k) / self.sample_rate
            cutoffs = [t for t in interrupts if offset_s < t < natural_end_s]
            if cutoffs:
                keep_samples = max(0, int(round((min(cutoffs) - offset_s) * self.sample_rate)))
                audio_16k = audio_16k[:keep_samples]

            start_sample = max(0, int(round(offset_s * self.sample_rate)))
            end_sample = start_sample + len(audio_16k)
            if end_sample > len(right):
                right = np.pad(right, (0, end_sample - len(right)))
            right[start_sample:end_sample] += audio_16k  # nadiren çakışırsa topla
        return left, right


class SessionLogger:
    """Her olayı zaman damgasıyla results/sessions/<zaman>.jsonl'a
    yazar. Hem ana thread hem worker thread'den çağrılır; kendi lock'u
    var."""

    def __init__(self, session_id: str, sessions_dir: Path = None, store=None):
        """store: şifreli kayıt (modules.secure_store.SessionStore); verilirse
        log <oturum>.jsonl.enc olarak her satır ayrı şifreli kayıtla yazılır."""
        self.dir = Path(sessions_dir) if sessions_dir else SETTINGS.base_dir / "results" / "sessions"
        if store is not None:
            self.dir = store.dir
        self.dir.mkdir(parents=True, exist_ok=True)
        if store is None:
            self.path = self.dir / f"{session_id}.jsonl"
            self._file = open(self.path, "a", encoding="utf-8")
        else:
            self.path = store.log_path(session_id)
            self._file = store.open_log(self.path)
        self._start = time.perf_counter()
        self._lock = threading.Lock()
        self._closed = False
        # İsteğe bağlı dinleyici (ör. arayüz): her kayıt yazıldıktan SONRA,
        # kilit dışında çağrılır. Beklememeli (arayüz sınırlı kuyruğa
        # put_nowait yapar); hata verirse olay yine dosyadadır.
        self.listener = None
        self._listener_failed = False

    @property
    def start(self) -> float:
        """elapsed_s'in 0 anı (perf_counter)."""
        return self._start

    def elapsed(self, t: float) -> float:
        """perf_counter anını oturum başından beri saniyeye çevirir."""
        return round(t - self._start, 3)

    def log(self, event: str, **fields) -> None:
        record = {"elapsed_s": round(time.perf_counter() - self._start, 3), "event": event, **fields}
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            if self._closed:
                # Kapanıştan sonra bitmeye çalışan (daemon) bir worker'ın
                # kaydı: dosya kapalı, açıkça bildirip atla.
                print(f"[SessionLogger] kapandıktan sonra gelen olay atlandı: {event}", file=sys.stderr)
                return
            self._file.write(line + "\n")
            self._file.flush()
        listener = self.listener
        if listener is not None:
            try:
                listener(record)
            except Exception as exc:  # dinleyici hatası kaydı ve sesi etkilemez
                if not self._listener_failed:
                    self._listener_failed = True
                    print(f"[SessionLogger] dinleyici hatası (sonrakiler yazılmaz): {exc!r}", file=sys.stderr)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._file.close()


class Controller:
    # Ctrl+C'de bitmemiş TÜM worker'lar için toplam bekleme üst sınırı (sn).
    SHUTDOWN_TIMEOUT_S = 5.0

    def __init__(self, ui: callable = None, *, components: dict | None = None, strategy=None, listener=None,
                 session_id: str | None = None, store=None, extra_start: dict | None = None):
        """components: arayüz gibi birden çok oturum açan bir çağıran için
        önceden kurulmuş (modelleri yüklü) bileşenler {mic, vad, asr, llm,
        tts, speaker}; verilirse kapanışta kapatılmaz (yalnızca mikrofon
        durdurulur, hoparlör susturulur). strategy: hazır strateji nesnesi.
        listener: SessionLogger.listener (her olay). session_id: oturum adı
        (varsayılan zaman damgası). store: şifreli kayıt (deney modu; log ve WAV
        diske yalnızca şifreli yazılır). extra_start: session_start'a eklenecek
        alanlar (ör. deney aşaması). Hiçbiri verilmezse davranış main.py ile
        aynıdır."""
        self._ui = ui or print

        self._owns_components = components is None
        if components is None:
            self.mic = MicStream()
            self.vad = VAD()
            self.asr = StreamingASR()
            self.llm = LLM()
            self.tts = TTS()
            self.speaker = SpeakerOut()
        else:
            for name in ("mic", "vad", "asr", "llm", "tts", "speaker"):
                setattr(self, name, components[name])
        self.strategy = strategy if strategy is not None else create_strategy()

        self.session_id = session_id or time.strftime("%Y%m%d_%H%M%S")
        self.store = store
        self._extra_start = dict(extra_start or {})
        # store yoksa çağrı eskisiyle aynı (testler SessionLogger'ı tek argümanla değiştirir)
        self.logger = SessionLogger(self.session_id, store=store) if store is not None else SessionLogger(self.session_id)
        self.logger.listener = listener
        # Dışarıdan durdurma (arayüz "Bitir"): ana döngü en geç bir okuma
        # zaman aşımında (0,1 sn) görür ve normal kapanışı yapar.
        self._stop_requested = threading.Event()
        self.recorder = SessionRecorder()

        self._state_lock = threading.Lock()
        self.state = LISTEN
        self.history = []  # [{"role": "user"/"assistant", "content": ...}]

        self._worker_thread: threading.Thread | None = None
        self._worker_cancel = _CancelEvent()
        # Bitmemiş olabilecek tüm worker'lar (kapanışta hepsi iptal edilip
        # beklenir). Yalnızca ana thread değiştirir.
        self._workers: list[tuple[threading.Thread, _CancelEvent]] = []
        # İptal kontrolü + speaker.play() (worker) ile cancel + speaker.stop()
        # (_do_interrupt) bu kilitle atomik yapılır: iptal edilmiş bir
        # worker yeni ses başlatamaz ve durumu değiştiremez. Kilit, sesin
        # başlamasını beklerken ya da speaker.wait() sırasında TUTULMAZ.
        self._playback_lock = threading.Lock()
        # Ctrl+C: önceki worker'ı bekleyen worker'lar bu bayrakla bırakır.
        self._shutting_down = threading.Event()
        self._last_partial_count = 0
        # Paylaşılan mikrofonun sayacı süreç boyunca artar: bu oturum kendi taşmalarını saysın.
        self._last_overflow_count = getattr(self.mic, "overflow_count", 0)
        self._utt_mode = UTT_TURN
        self._utt_id = 0  # her SPEECH_START'ta artar; loglarda konuşmaları eşler
        self._utt_phase = PHASE_LISTEN  # aktif konuşmanın onset fazı
        self._session_start_logged = False
        self._utt_onset_wall = None  # aktif konuşmanın onset'inin perf_counter karşılığı
        self._last_arrival_s = None  # son mikrofon chunk'ının geliş anı (perf_counter)

        # Karar motoru (ses-akışı zamanı; bkz. modules/decision.py).
        self.decision_window_ms = float(SETTINGS.barge_in_decision_window_ms)
        if self.decision_window_ms not in [float(w) for w in SETTINGS.decision_windows_ms]:
            raise ValueError(
                f"BARGE_IN_DECISION_WINDOW_MS={SETTINGS.barge_in_decision_window_ms} "
                f"DECISION_WINDOWS_MS={SETTINGS.decision_windows_ms} içinde olmalı"
            )
        self.engine = DecisionEngine(
            sample_rate=self.mic.sample_rate,
            windows_ms=SETTINGS.decision_windows_ms,
            vad_threshold=getattr(self.vad, "threshold", SETTINGS.vad_threshold),
            asr_at_ms=SETTINGS.decision_asr_at_ms,
            lead_ms=SETTINGS.barge_in_decision_lead_ms,
        )
        if not 0 <= SETTINGS.barge_in_decision_lead_ms < min(SETTINGS.decision_windows_ms):
            raise ValueError(
                f"BARGE_IN_DECISION_LEAD_MS={SETTINGS.barge_in_decision_lead_ms} 0 ile en küçük pencere arasında olmalı"
            )
        self.decision_asr_preroll_ms = float(SETTINGS.decision_asr_preroll_ms)
        # Karar ASR denemeleri: ayrı thread'lerde çalışır, sonuçları bu
        # kuyruktan ana thread toplar (karar motoru tek thread'de kalsın).
        self._decision_asr_results = queue.Queue()
        self._decision_asr_records = {}  # (utt, at_ms) -> kayıt

        # Asistan zaman çizelgesi (perf_counter): turlar ve çalınan cümleler.
        # Worker yazar, ana thread okur -> _timeline_lock.
        self._timeline_lock = threading.Lock()
        self._turns = []  # [{"id", "start_s", "end_s"}]
        self._segments = []  # [{"turn", "text", "start_s", "duration_ms", "end_s", "completed"}]
        self._current_turn = None

        self._turn_count = 0
        self._interrupt_count = 0
        # Gerçek barge-in (SPEAK) ile THINKING'deki kesintiler ayrı sayılır.
        self._interrupt_counts_by_state = {SPEAK: 0, THINKING: 0}
        self._response_latencies_ms = []
        self._interrupt_latencies_ms = []
        # Karar istatistikleri (oturum özeti için).
        self._decision_stats = []  # [{"decision", "source", "latency_ms", "compute_ms"}]
        self._assistant_finished_count = 0
        # utt -> {pencere_ms: ASR pencere anında hazır mıydı}; "ASR yetişti"
        # özeti yalnızca karar verilen (sayılan) konuşmalardan toplanır.
        self._window_asr_by_utt = {}

    # --- kurulum -----------------------------------------------------

    def load(self) -> None:
        """Açılışta modelleri yükler, LLM'i ve her iki whisper modelini
        (partial: tiny, final: small) ısıtır -- ilk kullanıcı cümlesi
        soğuk modele denk gelmesin diye."""
        self.asr.load()

        warmup_times = self.asr.warmup()
        self._ui(f"ASR ısınma (partial/tiny) : {warmup_times['partial'] * 1000:.0f} ms")
        self._ui(f"ASR ısınma (final/small)  : {warmup_times['final'] * 1000:.0f} ms")

        llm_warmup_s = self.llm.warmup()
        self._ui(f"LLM ısınma                : {llm_warmup_s * 1000:.0f} ms")

    # --- state yardımcıları -------------------------------------------

    def _get_state(self) -> str:
        with self._state_lock:
            return self.state

    def _set_state(self, new_state: str) -> None:
        with self._state_lock:
            old_state = self.state
            self.state = new_state
        if old_state != new_state:
            self.logger.log("state_change", frm=old_state, to=new_state)
            self._ui(f"[{new_state}]")

    # --- ana döngü ------------------------------------------------------

    def request_stop(self) -> None:
        """Başka bir thread'den: oturumu bitir (Ctrl+C ile aynı kapanış)."""
        self._stop_requested.set()

    def run(self) -> None:
        if not self._owns_components and hasattr(self.vad, "reset"):
            self.vad.reset()  # paylaşılan VAD: önceki oturumun durumu taşınmasın
        if not self._owns_components and hasattr(self.asr, "clear_session"):
            self.asr.clear_session()  # paylaşılan ASR: önceki oturumun sesi yeni konuşmaya eklenmesin
        self.mic.start()
        self._ui(f"[{self.state}]")

        try:
            while not self._stop_requested.is_set():
                chunk = self.mic.read_chunk(timeout=0.1)
                if chunk is None:
                    continue

                overflow_count = self.mic.overflow_count
                if overflow_count > self._last_overflow_count:
                    self.logger.log(
                        "mic_overflow", new=overflow_count - self._last_overflow_count, total=overflow_count
                    )
                    self._last_overflow_count = overflow_count

                arrival_s = self._chunk_arrival_time()
                self._last_arrival_s = arrival_s
                self.recorder.add_mic_chunk(chunk, self.mic.sample_rate)
                if not self._session_start_logged:
                    # session_start ilk chunk'tan SONRA: mikrofonun WAV içindeki
                    # başlangıç ofseti ancak o zaman bilinir.
                    self._log_session_start(len(chunk))

                # Her zaman, state'ten bağımsız: pre-roll telafi, karar motoru ve VAD.
                self.asr.feed_preroll(chunk)
                self.engine.push_audio(chunk, arrival_s)
                self.vad.feed(chunk)
                for window_end_ms, probability in getattr(self.vad, "window_probs", ()):
                    self.engine.push_vad(window_end_ms, probability)

                just_started = False
                for event in self.vad.events:
                    # Ses zamanına göre sıra: bu chunk'ta sonu olaydan ÖNCE
                    # gelen pencereler olaydan önce değerlendirilir (ör.
                    # 750 ms penceresi SPEECH_END'den önceyse kaybolmasın).
                    self._advance_decision(upto_ms=event.timestamp_ms)
                    if event.kind == "SPEECH_START":
                        self._utt_id += 1
                    # audio_ms/onset_ms: ses akışına göre (mikrofonun ilk
                    # örneğinden itibaren) ms; elapsed_s duvar saatidir.
                    vad_fields = {"kind": event.kind, "audio_ms": event.timestamp_ms, "utt": self._utt_id}
                    if event.kind == "SPEECH_START":
                        vad_fields["onset_ms"] = getattr(event, "onset_ms", None)
                    self.logger.log("vad_event", **vad_fields)
                    if event.kind == "SPEECH_START":
                        self._handle_speech_start(event)
                        just_started = True
                    elif event.kind == "SPEECH_END":
                        self._handle_speech_end(event)

                if self.vad.in_speech and not just_started and self._utt_mode != UTT_IGNORED:
                    self.asr.feed(chunk)

                self._advance_decision()
                self._check_pending_partials()
        except KeyboardInterrupt:
            pass
        finally:
            self._shutdown()

    def _log_session_start(self, chunk_samples: int | None) -> None:
        """bkz. log_session_start (tools/collect_session.py ile ortak)."""
        self._session_start_logged = True
        describe = getattr(self.strategy, "describe", None)
        log_session_start(
            self.logger, self.recorder, self.strategy.name, self.mic, self.speaker, self.vad, chunk_samples,
            **(describe() if describe else {}), **self._extra_start,
        )

    def _chunk_arrival_time(self) -> float:
        """Son okunan mikrofon chunk'ının callback'e geliş zamanı
        (perf_counter); MicStream bunu vermiyorsa okuma anı."""
        arrival = getattr(self.mic, "last_chunk_time", None)
        return arrival if arrival is not None else time.perf_counter()

    def _handle_speech_start(self, event=None, onset_wall: float | None = None) -> None:
        """event: VAD SPEECH_START olayı (onset_ms taşır). onset_wall
        verilmezse onset_ms'in duvar saati karşılığı karar motorundan
        bulunur; ikisi de yoksa (ör. testler) "şimdi" kullanılır."""
        self._last_partial_count = 0
        state = self._get_state()
        self._close_decision()  # önceki konuşmanın izlemesi (varsa) kapanır

        onset_ms = getattr(event, "onset_ms", None) if event is not None else None
        if onset_wall is None and onset_ms is not None:
            onset_wall = self.engine.audio_to_wall(onset_ms)
        if onset_wall is None:
            onset_wall = time.perf_counter()
        phase = self._assistant_phase_at(onset_wall)
        if phase == PHASE_LISTEN and state != LISTEN:
            # Zaman çizelgesi henüz tur görmüyor ama bir tur sürüyor (onset,
            # tur kaydından hemen önce): asistan sesi başlamadan başlayan
            # konuşma sayılır -> her stratejide hemen iptal.
            phase = PHASE_THINKING
        self._utt_phase = phase
        self._utt_onset_wall = onset_wall

        # Onset'te asistan konuşuyor/düşünüyordu ama SPEECH_START (~290 ms
        # sonra) işlendiğinde zaten susmuş: karar SAYILMAZ, normal tur.
        assistant_done = phase != PHASE_LISTEN and state == LISTEN

        # Karar ne olursa olsun kullanıcının konuşması KAYBOLMASIN diye
        # ASR'ı bu yeni konuşma için hemen resetleyip (pre-roll dahil)
        # beslemeye başlıyoruz. SPEAK'te başlayan konuşmada serbest partial
        # döngüsü yerine karar tiny'si sabit anlarda çalışır.
        self.asr.reset(partials=phase != PHASE_SPEAK or assistant_done)

        if phase == PHASE_LISTEN:
            self._utt_mode = UTT_TURN
            return

        if assistant_done:
            self._assistant_finished()
            return

        if phase == PHASE_THINKING:
            # Asistan sesi başlamadan önce başlayan konuşma: her stratejide
            # hemen iptal (stratejiye sorulmaz).
            self._utt_mode = UTT_TURN
            self.logger.log(
                "barge_in_decision", hook="pre_audio", decision=INTERRUPT, state=state, phase=phase, utt=self._utt_id
            )
            self._log_decision(INTERRUPT, source="pre_audio", state=state)
            self._do_interrupt(state)
            return

        # SPEAK: asistan sesi onset anında fiilen çalıyordu -- stratejiye sor
        # ve karar pencerelerini izlemeye başla.
        self._utt_mode = UTT_PENDING
        if onset_ms is not None:
            start_ms = getattr(event, "timestamp_ms", None) if event is not None else None
            self.engine.begin(self._utt_id, onset_ms, start_ms=start_ms)
        decision = self.strategy.on_user_speech_start()
        self.logger.log(
            "barge_in_decision",
            hook="on_user_speech_start",
            decision=decision,
            state=state,
            phase=phase,
            utt=self._utt_id,
        )
        if decision in (INTERRUPT, IGNORE):
            self._log_decision(decision, source="speech_start", state=state)
        self._apply_decision(decision, state)

    def _log_decision(self, decision: str, source: str, state: str, window_ms=None, compute_ms=None, **extra) -> None:
        """Uygulanan (ya da hemen verilen) kararı loglar.
        decision_latency_ms: gerçek ses başlangıcından (onset) karara kadar."""
        now = time.perf_counter()
        latency_ms = (now - self._utt_onset_wall) * 1000 if self._utt_onset_wall is not None else None
        self.logger.log(
            "decision",
            utt=self._utt_id,
            decision=decision,
            source=source,
            window_ms=window_ms,
            state=state,
            phase=self._utt_phase,
            decision_latency_ms=latency_ms,
            compute_ms=compute_ms,
            **extra,
        )
        self._decision_stats.append(
            {
                "utt": self._utt_id,
                "decision": decision,
                "source": source,
                "phase": self._utt_phase,
                "latency_ms": latency_ms,
                "compute_ms": compute_ms,
            }
        )
        self._ui(f"[karar] {decision} ({source}, {latency_ms:.0f} ms)" if latency_ms is not None else f"[karar] {decision}")

    # --- karar pencereleri ------------------------------------------------

    def _advance_decision(self, upto_ms: float | None = None) -> None:
        """Sesi gelmiş pencereleri değerlendirir (ana thread, her chunk);
        upto_ms: yalnızca sonu bu ses-akışı anına kadar olan pencereler."""
        self._drain_decision_asr()
        if not self.engine.active:
            return
        if self._utt_mode == UTT_PENDING and self._get_state() == LISTEN:
            self._assistant_finished()
        if self._utt_mode == UTT_PENDING:
            # Karar verildikten sonra (Y1'de SPEECH_START'ta, IGNORE/INTERRUPT,
            # assistant_finished) yeni karar tiny'si başlatılmaz; çalışmakta
            # olan deneme kesilmez, sonucu yine loglanır.
            self._schedule_decision_asr()
        for window_ms in self.engine.due_windows(upto_ms):
            self._evaluate_window(window_ms, TRIGGER_WINDOW)

    # --- karar için ASR ---------------------------------------------------

    def _schedule_decision_asr(self) -> None:
        """Sesi gelmiş karar ASR anları (onset+300, onset+520 ...) için
        tiny'yi ayrı thread'de başlatır; ana döngüyü bloklamaz."""
        onset = self.engine.onset_ms
        utt = self.engine.utt
        for at_ms in self.engine.asr_at_ms:
            key = (utt, at_ms)
            if key in self._decision_asr_records or onset + at_ms > self.engine.audio_ms + 1e-6:
                continue
            audio = self.engine.audio_between(onset - self.decision_asr_preroll_ms, onset + at_ms)
            self.engine.mark_asr_scheduled(at_ms)
            self._decision_asr_records[key] = {
                "started_s": None,
                "finished_s": None,
                "result": None,
                "busy": False,
                "windows": {},
                "closed": False,
                "logged": False,
            }
            threading.Thread(
                target=self._decision_asr_job, args=(utt, at_ms, audio), daemon=True
            ).start()

    def _decision_asr_job(self, utt, at_ms: float, audio: np.ndarray) -> None:
        started = time.perf_counter()
        try:
            result = self.asr.transcribe_decision(audio)
            error = None
        except Exception as exc:  # loglanır (ana thread), karar bekletilmez
            result, error = None, f"{type(exc).__name__}: {exc}"
        self._decision_asr_results.put((utt, at_ms, result, started, time.perf_counter(), error))

    def _drain_decision_asr(self) -> None:
        while True:
            try:
                utt, at_ms, result, started, finished, error = self._decision_asr_results.get_nowait()
            except queue.Empty:
                return
            record = self._decision_asr_records.get((utt, at_ms))
            if record is None:
                continue
            record["started_s"], record["finished_s"] = started, finished
            if error is not None:
                record["error"] = error
            elif result is None:
                record["busy"] = True
                self.logger.log("asr_busy", utt=utt, at_ms=at_ms)
            else:
                record["result"] = result
                if self.engine.active and self.engine.utt == utt:
                    self.engine.add_asr(
                        AsrAttempt(
                            at_ms=at_ms,
                            text=result.text,
                            no_speech_prob=result.no_speech_prob,
                            avg_logprob=result.avg_logprob,
                            transcribe_ms=(finished - started) * 1000,
                            started_s=started,
                            finished_s=finished,
                        )
                    )
            if record["closed"]:
                self._log_decision_asr(utt, at_ms, record)

    def _log_decision_asr(self, utt, at_ms: float, record: dict) -> None:
        if record["logged"]:
            return
        record["logged"] = True
        result = record["result"]
        started, finished = record["started_s"], record["finished_s"]
        self.logger.log(
            "decision_asr",
            utt=utt,
            at_ms=at_ms,
            start_s=self.logger.elapsed(started) if started is not None else None,
            end_s=self.logger.elapsed(finished) if finished is not None else None,
            transcribe_ms=(finished - started) * 1000 if started is not None and finished is not None else None,
            text=result.text if result else None,
            no_speech_prob=result.no_speech_prob if result else None,
            avg_logprob=result.avg_logprob if result else None,
            busy=record["busy"],
            error=record.get("error"),
            unfinished=record.get("unfinished", False),
            windows_in_time={str(int(w)): ok for w, ok in sorted(record["windows"].items())},
        )

    def _flush_decision_asr(self) -> None:
        """Kapanışta: aktif konuşmanın ve sonucu henüz gelmemiş tüm karar ASR
        denemelerini loglar (bitmemiş olanlar end_s=None, unfinished=true)."""
        self._drain_decision_asr()
        self._close_decision()
        for (utt, at_ms), record in list(self._decision_asr_records.items()):
            if not record["logged"]:
                record["unfinished"] = record["finished_s"] is None
                self._log_decision_asr(utt, at_ms, record)
        self._decision_asr_records = {}

    def _close_decision(self) -> None:
        """Konuşmanın pencere izlemesini kapatır; bitmiş ASR denemelerini
        loglar (bitmemişler, sonuçları gelince loglanır)."""
        if self.engine.active:
            utt = self.engine.utt
            for (rec_utt, at_ms), record in list(self._decision_asr_records.items()):
                if rec_utt != utt:
                    continue
                record["closed"] = True
                if record["finished_s"] is not None:
                    self._log_decision_asr(rec_utt, at_ms, record)
        self._decision_asr_records = {
            k: r for k, r in self._decision_asr_records.items() if not r["logged"]
        }
        self.engine.end()

    def _assistant_finished(self, revoked_decision: bool = False) -> None:
        """Asistan karar verilmeden kendiliğinden sustu: konuşma normal
        kullanıcı turu olur; karar SAYILMAZ. revoked_decision: karar
        loglanmıştı ama kesilecek ses kalmamıştı (istatistikten çıkarıldı)."""
        self._utt_mode = UTT_TURN
        self._assistant_finished_count += 1
        self.logger.log("assistant_finished", utt=self._utt_id, revoked_decision=revoked_decision)

    def _evaluate_window(self, window_ms: float, trigger: str) -> None:
        # Snapshot ile aynı kesim anı (lead ve SPEECH_START tabanı dahil).
        end_ms = min(self.engine.cut_ms(window_ms), self.engine.audio_ms)
        t_wall = self.engine.audio_to_wall(end_ms)
        if t_wall is None:
            t_wall = time.perf_counter()

        compute_start = time.perf_counter()
        # Gecikme ayrımı (kesimden karara): chunk_wait = kesimden sonra aynı chunk'ta
        # gelen ses (chunk tanesi), queue = chunk'ın gelişinden işlenmesine (ana döngü).
        timing = {"chunk_wait_ms": round(self.engine.audio_ms - end_ms, 3),
                  "queue_ms": (round((compute_start - self._last_arrival_s) * 1000, 3)
                               if self._last_arrival_s is not None else None)}
        snapshot = self.engine.snapshot(window_ms, self._context_at(t_wall), trigger=trigger)
        if trigger == TRIGGER_WINDOW:
            for (rec_utt, at_ms), record in self._decision_asr_records.items():
                if rec_utt == self.engine.utt and self.engine.asr_eligible(at_ms, window_ms):
                    # Pencere ANINDA hazır mıydı (snapshot ile aynı kural:
                    # deneme pencerenin gerçek kesimine ait ve kesimde bitmiş).
                    record["windows"][window_ms] = (
                        record["result"] is not None
                        and record["finished_s"] is not None
                        and record["finished_s"] <= t_wall
                    )
            # "ASR yetişti x/y": yalnızca bu pencereye ait bir deneme
            # PLANLANDIYSA (not_scheduled/not_due sayılmaz).
            if snapshot.asr_reason in (None, "late"):
                self._window_asr_by_utt.setdefault(self._utt_id, {})[window_ms] = snapshot.asr is not None
        decision = self.strategy.on_window(snapshot)
        compute_ms = (time.perf_counter() - compute_start) * 1000
        # Y3/Y5: sınıf olasılıkları, eşik, özellik/tahmin süresi (diğerlerinde None)
        details = getattr(self.strategy, "last_details", None)

        selected = trigger == TRIGGER_SPEECH_END or window_ms == self.decision_window_ms
        apply = selected and self._utt_mode == UTT_PENDING
        latency_ms = (time.perf_counter() - self._utt_onset_wall) * 1000 if self._utt_onset_wall else None
        self.logger.log(
            "decision_window",
            utt=self._utt_id,
            decision=decision,
            selected=selected,
            applied=apply,
            compute_ms=compute_ms,
            latency_ms=latency_ms,
            timing=timing,
            strategy_details=details,
            **snapshot.summary(),
        )
        if not apply:
            return

        state = self._get_state()
        if state == LISTEN:
            self._assistant_finished()
            return
        if decision not in (INTERRUPT, IGNORE):
            # Karar penceresinde yalnızca INTERRUPT/IGNORE geçerli; asistan
            # kullanıcının üstüne konuşmasın diye kesilir.
            self.logger.log("invalid_decision", utt=self._utt_id, decision=decision, window_ms=window_ms)
            decision = INTERRUPT
        self._log_decision(
            decision,
            source=trigger,
            state=state,
            window_ms=snapshot.window_ms,
            compute_ms=compute_ms,
            asr_late=snapshot.asr_late,
            strategy_details=details,
            voiced_ms=snapshot.voiced_ms,
        )
        self._apply_decision(decision, state)

    # --- asistan zaman çizelgesi -----------------------------------------

    def _assistant_phase_at(self, t: float) -> str:
        """t anında (perf_counter) asistanın fazı (bkz. context.assistant_phase_at)."""
        with self._timeline_lock:
            turns = [dict(t_) for t_ in self._turns]
            segments = [dict(s) for s in self._segments]
        return assistant_phase_at(turns, segments, t)

    def _context_at(self, t: float):
        """t anına (perf_counter) kadar bilinen asistan bağlamı (bkz. context.context_at)."""
        with self._timeline_lock:
            turns = [dict(t_) for t_ in self._turns]
            segments = [dict(s) for s in self._segments]
        return context_at(turns, segments, t)

    def _apply_decision(self, decision: str, state: str) -> None:
        """Bekleyen (UTT_PENDING) konuşma için stratejinin kararını uygular."""
        if decision == INTERRUPT:
            self._utt_mode = UTT_TURN
            self._do_interrupt(state)
        elif decision == IGNORE:
            # Bu konuşma bitene kadar stratejiye bir daha sorulmaz.
            self._utt_mode = UTT_IGNORED
            self.asr.discard()

    def _handle_speech_end(self, event=None) -> None:
        """event: VAD SPEECH_END olayı (timestamp_ms taşır); tur başlangıcı
        onun duvar saati karşılığıyla (chunk geliş zamanı) kaydedilir."""
        self.logger.log("speech_end", utt=self._utt_id)
        mode = self._utt_mode
        self._utt_mode = UTT_TURN

        if mode == UTT_IGNORED:
            # Asistan bu arada susmuş olsa bile yeni tur sayılmaz.
            self.asr.discard()
            self._close_decision()
            return

        # Karar bekleyen konuşma: asistan bu arada sustuysa normal tur
        # (assistant_finished, karar sayılmaz); hâlâ konuşuyorsa karar
        # penceresi dolmadan SPEECH_END geldi -> karar şimdi verilir.
        state = self._get_state()
        if mode == UTT_PENDING and state == LISTEN:
            self._assistant_finished()
        elif mode == UTT_PENDING and self.engine.active:
            self._utt_mode = UTT_PENDING
            self._evaluate_window(self.decision_window_ms, TRIGGER_SPEECH_END)
            if self._utt_mode == UTT_IGNORED:
                self._utt_mode = UTT_TURN
                self._close_decision()
                return
            self._utt_mode = UTT_TURN
        elif mode == UTT_PENDING:
            # Karar motoru izlemiyor (onset bilinmiyor): eski hook.
            decision = self.strategy.on_user_speech_end()
            self.logger.log("barge_in_decision", hook="on_user_speech_end", decision=decision, state=state)
            if decision != INTERRUPT:
                # Asistan konuşmaya devam ediyor; bu konuşmayı yok say.
                self.asr.discard()
                return
            self._do_interrupt(state)
        self._close_decision()

        # Ana thread burada BLOKLANMAZ: ses hızlıca kopyalanıp konuşma
        # kapatılır; final transcribe, önceki worker'ı bekleme ve LLM/TTS
        # yeni worker thread'inde yapılır. Durum hemen THINKING olur.
        speech_end_at = time.perf_counter()
        audio, utt_index = self.asr.close_utterance()
        self._set_state(THINKING)

        # Tur başlangıcı onset'lerle AYNI saatte: SPEECH_END chunk'ının geliş
        # zamanı. İşleme anı (speech_end_at) ana döngü gecikirse sonraki
        # onset'ten sonraya düşer ve THINKING'deki konuşma LISTEN sayılırdı.
        turn_start = None
        if event is not None and getattr(event, "timestamp_ms", None) is not None:
            turn_start = self.engine.audio_to_wall(event.timestamp_ms)
        turn = {"id": self._utt_id, "start_s": turn_start if turn_start is not None else speech_end_at, "end_s": None}
        with self._timeline_lock:
            self._turns.append(turn)
            self._turns = self._turns[-20:]
            self._segments = [s for s in self._segments if s["turn"] in {t["id"] for t in self._turns}]
        self._current_turn = turn

        previous_worker = self._worker_thread
        self._worker_cancel = _CancelEvent()
        self._worker_thread = threading.Thread(
            target=self._response_worker,
            args=(audio, utt_index, self._utt_id, speech_end_at, previous_worker, self._worker_cancel, turn),
            daemon=True,
        )
        self._worker_thread.start()
        self._workers = [(t, ev) for t, ev in self._workers if t.is_alive()]
        self._workers.append((self._worker_thread, self._worker_cancel))

    def _check_pending_partials(self) -> None:
        """THINKING/SPEAK sırasında (henüz kesinti kararı verilmemiş bir
        konuşma varsa) yeni partial geldikçe stratejiye sorar. VadOnlyStrategy
        speech_start'ta zaten karar verdiği için bu yol pratikte hiç
        çalışmaz; ileride WAIT dönebilecek stratejiler için hazır bekler."""
        state = self._get_state()
        if self._utt_mode != UTT_PENDING or state == LISTEN or not self.vad.in_speech:
            return

        partials = self.asr.partials
        if len(partials) <= self._last_partial_count:
            return
        self._last_partial_count = len(partials)

        latest_text = partials[-1][1]
        decision = self.strategy.on_partial(latest_text)
        self.logger.log("barge_in_decision", hook="on_partial", decision=decision, state=state)
        self._apply_decision(decision, state)

    def _do_interrupt(self, decision_state: str) -> None:
        """decision_state: kesinti kararının verildiği andaki durum. Durum
        kilit altında YENİDEN okunur: worker karar ile bu an arasında
        doğal olarak bitip LISTEN'a döndüyse kesilecek bir şey yoktur;
        kesinti ve gecikmesi SAYILMAZ (konuşma normal kullanıcı turu olur).
        Sayımda kilit altındaki durum kullanılır (SPEAK = gerçek barge-in,
        THINKING = asistan henüz ses çalmadan iptal)."""
        interrupt_at = time.perf_counter()
        with self._playback_lock:
            state = self._get_state()
            skipped = state == LISTEN
            if not skipped:
                self._worker_cancel.cancel("user")
                self.speaker.stop()
                self._set_state(LISTEN)
                if self._current_turn is not None:
                    with self._timeline_lock:
                        if self._current_turn["end_s"] is None:
                            self._current_turn["end_s"] = interrupt_at
        if skipped:
            self.logger.log("interrupt_skipped", reason="already_listen", decision_state=decision_state)
            # Durum, karar ile kilit arasındaki kısa sürede LISTEN oldu: bu
            # konuşma için az önce sayılan karar geri alınır (karar sayılmaz).
            if self._decision_stats and self._decision_stats[-1].get("utt") == self._utt_id:
                self._decision_stats.pop()
                self._assistant_finished(revoked_decision=True)
            return
        self.llm.cancel()

        deadline = interrupt_at + 0.5
        while (
            self.speaker.last_silence_at is None or self.speaker.last_silence_at < interrupt_at
        ) and time.perf_counter() < deadline:
            time.sleep(0.001)

        if self.speaker.last_silence_at is not None and self.speaker.last_silence_at >= interrupt_at:
            silence_at = self.speaker.last_silence_at
            cutoff_ms = (silence_at - interrupt_at) * 1000
        else:
            silence_at = time.perf_counter()
            cutoff_ms = (silence_at - interrupt_at) * 1000

        # Oturum kaydı: o an çalmakta olan cümle, kayıtta da (gerçekte
        # duyulduğu gibi) tam bu noktada kesilsin.
        self.recorder.mark_interrupt(silence_at)

        self._interrupt_count += 1
        # pre_audio iptali (onset asistan sesinden önce) kilit altındaki durum
        # SPEAK olsa bile (ilk cümle SPEECH_START işlenmeden başladıysa)
        # barge-in sayılmaz: THINKING kovasına girer, kesinti gecikmesine girmez.
        bucket = THINKING if self._utt_phase == PHASE_THINKING else state
        self._interrupt_counts_by_state[bucket] = self._interrupt_counts_by_state.get(bucket, 0) + 1
        if bucket == SPEAK:
            # Kesinti gecikmesi yalnızca gerçekten ses çalarken anlamlı.
            self._interrupt_latencies_ms.append(cutoff_ms)
        self.logger.log(
            "interrupt",
            cutoff_ms=cutoff_ms,
            state=state,
            phase=self._utt_phase,
            counted_as=bucket,
            interrupt_at_s=self.logger.elapsed(interrupt_at),
        )
        self._ui(f"⚡ KESİLDİ ({cutoff_ms:.0f} ms)")

    # --- worker (LLM -> TTS -> SpeakerOut) --------------------------------

    def _wait_previous_worker(self, previous_worker: threading.Thread | None, utt_id: int) -> None:
        """Önceki worker bitene kadar bekler: aynı anda iki worker
        LLM/TTS/SpeakerOut kullanmasın ve konuşma geçmişi sırası
        bozulmasın. 2 sn'yi aşarsa loglanır ama yine de beklenir."""
        if previous_worker is None:
            return
        wait_start = time.perf_counter()
        previous_worker.join(timeout=2.0)
        if previous_worker.is_alive():
            self.logger.log("worker_wait_slow", utt=utt_id, waited_ms=(time.perf_counter() - wait_start) * 1000)
            while previous_worker.is_alive() and not self._shutting_down.is_set():
                previous_worker.join(timeout=0.1)
            waited_ms = (time.perf_counter() - wait_start) * 1000
            self.logger.log("worker_wait_done", utt=utt_id, waited_ms=waited_ms)

    def _response_worker(
        self,
        audio: np.ndarray,
        utt_index: int,
        utt_id: int,
        speech_end_at: float,
        previous_worker: threading.Thread | None,
        cancel_event: _CancelEvent,
        turn: dict | None = None,
    ) -> None:
        """Turun asistan zaman çizelgesindeki bitişini HER çıkış yolunda
        (boş metin, ASR hatası, kapanış, normal bitiş) kaydeder; yoksa
        sonraki konuşmalar yanlışlıkla THINKING fazında sayılır."""
        try:
            self._response_worker_body(
                audio, utt_index, utt_id, speech_end_at, previous_worker, cancel_event, turn
            )
        finally:
            if turn is not None:
                with self._timeline_lock:
                    if turn["end_s"] is None:
                        turn["end_s"] = time.perf_counter()
                    start_s, end_s = turn["start_s"], turn["end_s"]
                # Faz/bağlam için canlıdaki turun aynısı (tools/replay_session.py).
                self.logger.log(
                    "turn_timeline", utt=turn["id"], start_s=self.logger.elapsed(start_s), end_s=self.logger.elapsed(end_s)
                )

    def _response_worker_body(
        self,
        audio: np.ndarray,
        utt_index: int,
        utt_id: int,
        speech_end_at: float,
        previous_worker: threading.Thread | None,
        cancel_event: _CancelEvent,
        turn: dict | None,
    ) -> None:
        """(önceki worker'ı bekle) -> final ASR -> LLM -> TTS -> SpeakerOut.
        İptal edilse bile kullanıcının metni geçmişe (konuşma sırasıyla)
        eklenir; iptal edildiyse LLM çağrılmaz."""
        # Önce sıra: önceki worker'ın final ASR'ı ve geçmiş yazımı bitsin.
        self._wait_previous_worker(previous_worker, utt_id)
        if self._shutting_down.is_set():
            return

        try:
            result = self.asr.transcribe_final(audio, utt_index)
        except Exception as exc:
            # Final ASR çöktü (model/disk/bellek hatası): durum THINKING'de
            # takılmasın; hata loglanır, iptal edilmediyse LISTEN'a dönülür.
            # Sonraki worker'lar bu worker'ı join ettiği için çalışmaya devam eder.
            self.logger.log("asr_error", utt=utt_id, error=f"{type(exc).__name__}: {exc}")
            self._ui(f"[ASR hata: {exc}]")
            with self._playback_lock:
                if not cancel_event.is_set():
                    self._set_state(LISTEN)
            return
        self.logger.log(
            "asr_final",
            text=result.text,
            no_speech_prob=result.no_speech_prob,
            avg_logprob=result.avg_logprob,
            utt=utt_id,
        )

        user_text = result.text.strip()
        if not user_text:
            self._ui("(konuşma algılanamadı, dinlemeye devam)")
            with self._playback_lock:
                if not cancel_event.is_set():
                    self._set_state(LISTEN)
            return

        self._ui(f"Sen: {user_text}")
        self._turn_count += 1
        messages = list(self.history) + [{"role": "user", "content": user_text}]

        played_sentences = []
        interrupted = False
        llm_failed = False
        first_sentence = True

        try:
            if cancel_event.is_set():
                # THINKING'de (final ASR sürerken) kesildi: LLM çağrılmaz.
                return
            self.logger.log("llm_start")
            for sentence in self.llm.stream_sentences(messages):
                if cancel_event.is_set():
                    interrupted = True
                    break
                spoken = strip_stage_notes(sentence)
                if spoken != sentence:
                    # ham metin logda kalır; harf kalmadıysa seslendirilmez, geçmişe girmez
                    self.logger.log("llm_sentence", text=sentence, spoken=spoken or None, stage_note=True)
                    if not spoken:
                        continue
                else:
                    self.logger.log("llm_sentence", text=sentence)
                sentence = spoken

                audio, sample_rate = self.tts.synthesize(sentence)

                # İptal kontrolü ve play() aynı kilit altında: _do_interrupt
                # araya giremez, iptalden sonra yeni ses başlamaz.
                with self._playback_lock:
                    if cancel_event.is_set():
                        interrupted = True
                        break
                    play_call_time = time.perf_counter()
                    sentence_id = self.speaker.play(audio, sample_rate)
                actual_start = self._poll_actual_sound_start(play_call_time)
                self.recorder.add_speaker_audio(actual_start, audio, sample_rate)
                segment = {
                    "turn": turn["id"] if turn else None,
                    "text": sentence,
                    "start_s": actual_start,
                    "duration_ms": len(audio) / sample_rate * 1000.0,
                    "end_s": None,
                    "completed": False,
                }
                with self._timeline_lock:
                    self._segments.append(segment)

                if first_sentence:
                    first_sentence = False
                    response_latency_ms = (actual_start - speech_end_at) * 1000
                    self._response_latencies_ms.append(response_latency_ms)
                    self.logger.log("response_latency", ms=response_latency_ms)
                    with self._playback_lock:
                        if not cancel_event.is_set():
                            self._set_state(SPEAK)

                # sound_start_s/duration_ms/played_ms: zaman çizelgesindeki
                # cümlenin aynısı (bağlamın çevrimdışı tekrarı için).
                self.logger.log(
                    "tts_start",
                    text=sentence,
                    utt=segment["turn"],
                    sound_start_s=self.logger.elapsed(actual_start),
                    duration_ms=segment["duration_ms"],
                )
                self.speaker.wait()
                played_id, played_ms = self.speaker.playback_position()
                if played_id != sentence_id:
                    played_ms = segment["duration_ms"]  # beklenmez: tek worker oynatır
                with self._timeline_lock:
                    segment["end_s"] = actual_start + played_ms / 1000.0
                    segment["completed"] = not cancel_event.is_set()
                self.logger.log("tts_end", text=sentence, played_ms=played_ms, completed=segment["completed"])

                if cancel_event.is_set():
                    part = played_part(sentence, played_ms, segment["duration_ms"])
                    if part:
                        played_sentences.append(part)
                    interrupted = True
                    break

                played_sentences.append(sentence)
                self._ui(f"Asistan: {sentence}")
        except RuntimeError as exc:
            llm_failed = True
            self.logger.log("llm_error", error=str(exc))
            self._ui(f"[LLM hata: {exc}]")
        except Exception as exc:
            # TTS (piper), hoparlör ya da başka bir beklenmeyen hata: worker
            # sessizce ölmesin; loglanır, tur reason="error" ile kapanır ve
            # (iptal edilmediyse) finally'de LISTEN'a dönülür.
            llm_failed = True
            self.logger.log("worker_error", error=f"{type(exc).__name__}: {exc}")
            self._ui(f"[Worker hata: {exc}]")
        finally:
            self.history.append({"role": "user", "content": user_text})
            if played_sentences:
                self.history.append({"role": "assistant", "content": " ".join(played_sentences)})
            # reason: "user" (kullanıcı kesintisi; THINKING'de, ilk ses çalmadan
            # iptal edilen turlar dahil), "shutdown" (Ctrl+C; kesinti SAYILMAZ),
            # "error" (LLM/TTS/hoparlör hatası) ya da "completed".
            if cancel_event.is_set():
                reason = getattr(cancel_event, "reason", None) or "user"
            else:
                reason = "error" if llm_failed else "completed"
            interrupted = reason == "user"
            self.logger.log("turn_end", interrupted=interrupted, played=len(played_sentences), reason=reason,
                            history_text=" ".join(played_sentences) if played_sentences else None)
            with self._playback_lock:
                if not cancel_event.is_set():
                    self._set_state(LISTEN)

    def _poll_actual_sound_start(self, play_call_time: float) -> float:
        """bkz. wait_sound_start (tools/collect_session.py ile ortak)."""
        return wait_sound_start(self.speaker, play_call_time, self.logger)

    # --- kapanış -------------------------------------------------------

    def _stop_workers(self) -> None:
        """Bitmemiş TÜM worker'ları iptal eder ve toplam SHUTDOWN_TIMEOUT_S
        içinde bitmelerini bekler; ASR/hoparlör/logger ancak bundan sonra
        kapatılır. Bir worker o an final transcribe'ın içinde olabilir (1-2
        sn). Süre dolarsa uyarı basılır ve beklemeden devam edilir (worker'lar
        daemon thread)."""
        self._shutting_down.set()
        workers = [(t, ev) for t, ev in self._workers if t.is_alive()]
        if not workers:
            return
        with self._playback_lock:
            for _thread, cancel_event in workers:
                cancel_event.cancel("shutdown")
            self.speaker.stop()
        self.llm.cancel()

        deadline = time.perf_counter() + self.SHUTDOWN_TIMEOUT_S
        for thread, _cancel_event in workers:
            thread.join(timeout=max(0.0, deadline - time.perf_counter()))
        still_alive = sum(1 for thread, _ in workers if thread.is_alive())
        if still_alive:
            print(
                f"{still_alive} worker {self.SHUTDOWN_TIMEOUT_S:.0f} sn içinde bitmedi, beklemeden kapatılıyor.",
                file=sys.stderr,
            )

    def _shutdown(self) -> None:
        try:
            self._stop_workers()
        except Exception as exc:
            print(f"Worker kapatılırken hata: {exc}", file=sys.stderr)

        if not self._session_start_logged:
            self._log_session_start(None)  # hiç mikrofon chunk'ı gelmedi
        try:
            self._flush_decision_asr()
        except Exception as exc:
            print(f"Karar ASR kayıtları yazılırken hata: {exc}", file=sys.stderr)

        closers = (
            (("StreamingASR", self.asr.close), ("SpeakerOut", self.speaker.close))
            if self._owns_components
            else (("SpeakerOut", self.speaker.stop),)  # paylaşılan: kapatma, sustur
        ) + (("MicStream", self.mic.stop),)
        for label, closer in closers:
            try:
                closer()
            except Exception as exc:
                print(f"{label} kapatılırken hata: {exc}", file=sys.stderr)

        wav_path = self.logger.dir / f"{self.session_id}.wav"
        try:
            if self.store is not None:
                wav_path = self.store.save_wav(self.recorder, self.session_id)
            else:
                self.recorder.save(wav_path)
        except Exception as exc:
            print(f"Oturum ses kaydı yazılamadı: {exc}", file=sys.stderr)
            wav_path = None

        self.logger.log(
            "session_end",
            turns=self._turn_count,
            interrupts=self._interrupt_count,
            interrupts_speak=self._interrupt_counts_by_state.get(SPEAK, 0),
            interrupts_thinking=self._interrupt_counts_by_state.get(THINKING, 0),
            **self._decision_summary(),
        )
        self.logger.close()
        self._print_summary(wav_path)

    def _decision_summary(self) -> dict:
        """Karar sayıları, gecikme medyanı/%95'i ve pencere başına ASR yetişme."""
        counts = {}
        for d in self._decision_stats:
            key = f"{d['decision']}/{d['source']}"
            counts[key] = counts.get(key, 0) + 1
        # Karar gecikmesi yalnızca SPEAK'te verilen strateji kararlarından;
        # asistan sesi başlamadan yapılan pre_audio iptalleri ayrı.
        speak = [d for d in self._decision_stats if d.get("phase") == PHASE_SPEAK and d["source"] != "pre_audio"]
        pre_audio = [d for d in self._decision_stats if d["source"] == "pre_audio"]
        latencies = [d["latency_ms"] for d in speak if d["latency_ms"] is not None]
        pre_latencies = [d["latency_ms"] for d in pre_audio if d["latency_ms"] is not None]
        computes = [d["compute_ms"] for d in self._decision_stats]
        return {
            "decisions": counts,
            "assistant_finished": self._assistant_finished_count,
            "decision_latency_median_ms": statistics.median(latencies) if latencies else None,
            "decision_latency_p95_ms": _percentile(latencies, 95),
            "pre_audio_interrupts": len(pre_audio),
            "pre_audio_latency_median_ms": statistics.median(pre_latencies) if pre_latencies else None,
            "compute_median_ms": statistics.median([v for v in computes if v is not None])
            if any(v is not None for v in computes)
            else None,
            "asr_in_time": self._asr_in_time(),
        }

    def _asr_in_time(self) -> dict:
        """Pencere başına [yetişti, toplam]; yalnızca karar verilen
        konuşmalar (assistant_finished / geri alınan kararlar hariç)."""
        decided = {d["utt"] for d in self._decision_stats if d["source"] != "pre_audio"}
        stats = {}
        for utt, windows in self._window_asr_by_utt.items():
            if utt not in decided:
                continue
            for window_ms, ok in windows.items():
                stat = stats.setdefault(window_ms, [0, 0])
                stat[0] += 1 if ok else 0
                stat[1] += 1
        return {str(int(w)): stat for w, stat in sorted(stats.items())}

    def _print_summary(self, wav_path: Path = None) -> None:
        print("\n=== Oturum özeti ===")
        print(f"Strateji       : {self.strategy.name}")
        print(f"Tur sayısı     : {self._turn_count}")
        print(
            f"Kesinti sayısı : {self._interrupt_count} "
            f"(SPEAK/barge-in: {self._interrupt_counts_by_state.get(SPEAK, 0)}, "
            f"THINKING: {self._interrupt_counts_by_state.get(THINKING, 0)})"
        )

        if self._response_latencies_ms:
            avg = sum(self._response_latencies_ms) / len(self._response_latencies_ms)
            print(f"\nYanıt gecikmesi (SPEECH_END -> ilk ses), ortalama {avg:.0f} ms:")
            for i, ms in enumerate(self._response_latencies_ms, 1):
                print(f"  tur {i}: {ms:.0f} ms")

        if self._interrupt_latencies_ms:
            avg = sum(self._interrupt_latencies_ms) / len(self._interrupt_latencies_ms)
            print(f"\nKesinti gecikmesi (yalnızca SPEAK; karar -> sessizlik), ortalama {avg:.0f} ms:")
            for i, ms in enumerate(self._interrupt_latencies_ms, 1):
                print(f"  kesinti {i}: {ms:.0f} ms")

        summary = self._decision_summary()
        if summary["decisions"] or summary["assistant_finished"]:
            print("\nKararlar (asistan konuşurken başlayan konuşmalar):")
            for key, count in sorted(summary["decisions"].items()):
                print(f"  {key}: {count}")
            print(f"  assistant_finished (karar sayılmaz): {summary['assistant_finished']}")
            if summary["decision_latency_median_ms"] is not None:
                print(
                    f"  Karar gecikmesi (SPEAK strateji kararları; gerçek ses başlangıcı -> karar): medyan "
                    f"{summary['decision_latency_median_ms']:.0f} ms, %95 {summary['decision_latency_p95_ms']:.0f} ms"
                )
            if summary["pre_audio_interrupts"]:
                median = summary["pre_audio_latency_median_ms"]
                print(
                    f"  pre_audio iptalleri (asistan sesi başlamadan): {summary['pre_audio_interrupts']}"
                    + (f", gecikme medyanı {median:.0f} ms" if median is not None else "")
                )
            for window, (ok, total) in summary["asr_in_time"].items():
                print(f"  {window} ms penceresi: ASR yetişti {ok}/{total}")

        print(f"\nOturum log kaydı: {self.logger.path}")
        if wav_path is not None:
            print(f"Oturum ses kaydı: {wav_path}")


def _percentile(values: list, q: float) -> float | None:
    """En yakın sıra yöntemiyle yüzdelik (q: 0-100)."""
    ordered = sorted(v for v in values if v is not None)
    if not ordered:
        return None
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return ordered[rank - 1]


def main() -> None:
    controller = Controller()
    print("Modeller yükleniyor ve LLM ısıtılıyor...")
    controller.load()
    print("Hazır. Konuşmaya başlayabilirsiniz (çıkmak için Ctrl+C).\n")
    controller.run()


if __name__ == "__main__":
    main()
