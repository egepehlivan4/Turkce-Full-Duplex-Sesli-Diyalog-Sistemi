"""
Donanımsız testler için sahte nesneler.

Bu modül İLK import edilmeli: ağır/donanıma bağlı üçüncü taraf
kütüphaneleri (sounddevice, faster_whisper, torch, silero_vad, piper)
sys.modules'te sahte modüllerle değiştirir; böylece mikrofon, hoparlör,
model dosyası ya da Ollama olmadan modules.* import edilebilir.

Sonra Controller, make_controller() ile sahte bileşenlerle kurulur ve
oturum logu geçici bir klasöre yazılır (results/ altına hiçbir şey
yazılmaz).
"""

import sys
import threading
import time
import types
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _install_stub_modules() -> None:
    sd = types.ModuleType("sounddevice")
    sd.InputStream = mock.MagicMock(name="InputStream")
    sd.OutputStream = mock.MagicMock(name="OutputStream")
    sd.play = mock.MagicMock(name="play")
    sd.wait = mock.MagicMock(name="wait")

    fw = types.ModuleType("faster_whisper")
    fw.WhisperModel = mock.MagicMock(name="WhisperModel")

    torch = types.ModuleType("torch")
    torch.set_num_threads = lambda n: None
    torch.from_numpy = lambda arr: arr
    torch.Tensor = type("Tensor", (), {})  # scipy dizi türü denetimi torch.Tensor arar
    torch.no_grad = mock.MagicMock(name="no_grad")

    silero = types.ModuleType("silero_vad")
    silero.load_silero_vad = lambda: mock.MagicMock(name="silero_model")

    piper = types.ModuleType("piper")
    piper.PiperVoice = mock.MagicMock(name="PiperVoice")

    for name, module in (
        ("sounddevice", sd),
        ("faster_whisper", fw),
        ("torch", torch),
        ("silero_vad", silero),
        ("piper", piper),
    ):
        sys.modules[name] = module


_install_stub_modules()

from modules import controller as controller_mod  # noqa: E402
from modules.asr import TranscriptionResult  # noqa: E402
from modules.strategies import BargeInStrategy, VadOnlyStrategy  # noqa: E402
from modules.vad import VADEvent  # noqa: E402

SAMPLE_RATE = 16000
CHUNK = np.zeros(320, dtype=np.float32)  # 20 ms


class ResourceMonitor:
    """LLM akışı ve TTS sentezi süresince o worker thread'ini "aktif"
    sayar (thread başına sayaçlı, iç içe kullanım desteklenir). Aynı anda
    birden fazla thread aktifse ya da SpeakerOut çağrısında başka bir
    thread aktifse ihlal sayar."""

    def __init__(self):
        self._lock = threading.Lock()
        self._depth = {}  # thread_ident -> iç içe kullanım sayısı
        self.violations = 0
        self.max_concurrent = 0

    @property
    def active(self) -> set:
        with self._lock:
            return set(self._depth)

    def enter(self) -> None:
        ident = threading.get_ident()
        with self._lock:
            self._depth[ident] = self._depth.get(ident, 0) + 1
            self.max_concurrent = max(self.max_concurrent, len(self._depth))
            if len(self._depth) > 1:
                self.violations += 1

    def leave(self) -> None:
        ident = threading.get_ident()
        with self._lock:
            depth = self._depth.get(ident, 0) - 1
            if depth > 0:
                self._depth[ident] = depth
            else:
                self._depth.pop(ident, None)

    def check(self) -> None:
        with self._lock:
            if len(self._depth) > 1:
                self.violations += 1


class FakeLLM:
    def __init__(self, monitor: ResourceMonitor, sentences=("Birinci cümle.", "İkinci cümle."), delay_s=0.005):
        self.monitor = monitor
        self.sentences = list(sentences)
        self.delay_s = delay_s
        self.calls = []  # her çağrıdaki messages
        self.cancel_count = 0

    def stream_sentences(self, messages):
        self.calls.append(list(messages))
        self.monitor.enter()
        try:
            for sentence in self.sentences:
                time.sleep(self.delay_s)
                yield sentence
        finally:
            self.monitor.leave()

    def cancel(self):
        self.cancel_count += 1

    def warmup(self):
        return 0.0


class FakeTTS:
    def __init__(self, monitor: ResourceMonitor, delay_s=0.005, audio_s=0.05):
        self.monitor = monitor
        self.delay_s = delay_s
        self.audio_s = audio_s
        self.calls = 0
        self.fail_with = None  # testler: ayarlanırsa synthesize() bunu fırlatır

    def synthesize(self, text):
        self.calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        self.monitor.enter()
        try:
            time.sleep(self.delay_s)
        finally:
            self.monitor.leave()
        return np.zeros(int(22050 * self.audio_s), dtype=np.float32), 22050


class FakeSpeaker:
    """SpeakerOut taklidi: play() sesi sound_delay_s sonra "başlatır"
    (last_sound_at), ses süresi dolunca ya da stop()'ta biter."""

    def __init__(self, monitor: ResourceMonitor, sound_delay_s=0.008):
        self.monitor = monitor
        self.sound_delay_s = sound_delay_s
        self.last_sound_at = None
        self.last_silence_at = time.perf_counter()
        self.events = []  # [(kind, perf_counter, thread_ident)]
        self._lock = threading.Lock()
        self._finished = threading.Event()
        self._finished.set()
        self._generation = 0
        self._sound_start = None
        self._sound_end = None
        self._play_id = 0  # play()'in döndürdüğü cümle kimliği (stop() değiştirmez)
        # Testler için: ayarlanırsa play() sesi kuyruğa koymadan ÖNCE bunu
        # çağırır (ör. bir Event ile bekleyip yarışı zorlamak için).
        self.before_play_hook = None

    def play(self, audio, sample_rate):
        self.monitor.check()
        if self.before_play_hook is not None:
            self.before_play_hook()
        now = time.perf_counter()
        with self._lock:
            self._generation += 1
            generation = self._generation
            self._play_id += 1
            play_id = self._play_id
            self.events.append(("play", now, threading.get_ident()))
            self._finished.clear()
            self._sound_start = None
            self._sound_end = None
        duration_s = len(audio) / sample_rate

        def _start():
            with self._lock:
                if generation == self._generation and not self._finished.is_set():
                    self.last_sound_at = time.perf_counter()
                    self._sound_start = self.last_sound_at

        def _end():
            with self._lock:
                if generation == self._generation:
                    self._finished.set()
                    self.last_silence_at = time.perf_counter()
                    if self._sound_start is not None:
                        self._sound_end = self.last_silence_at

        threading.Timer(self.sound_delay_s, _start).start()
        threading.Timer(self.sound_delay_s + duration_s, _end).start()
        return play_id

    def playback_position(self):
        """(son play()'in kimliği, fiilen çaldığı ms: ses başlangıcından bitiş/stop'a ya da şimdiye)."""
        with self._lock:
            start, end, sid = self._sound_start, self._sound_end, self._play_id
        if start is None:
            return sid, 0.0
        return sid, ((end if end is not None else time.perf_counter()) - start) * 1000.0

    @property
    def played_ms(self) -> float:
        return self.playback_position()[1]

    def wait(self):
        self._finished.wait()

    def stop(self):
        with self._lock:
            self._generation += 1
            if self._sound_start is not None and self._sound_end is None:
                self._sound_end = time.perf_counter()
            self.events.append(("stop", time.perf_counter(), threading.get_ident()))
            self._finished.set()
            self.last_silence_at = time.perf_counter()

    def close(self):
        self.stop()

    def plays(self):
        return [e for e in self.events if e[0] == "play"]


class FakeASR:
    """StreamingASR taklidi. Hem yeni (close_utterance/transcribe_final/
    discard) hem eski (finalize) arayüzü vardır; böylece aynı testler eski
    kodda da çalıştırılabilir."""

    def __init__(self, texts=("merhaba",), final_delay_s=0.0, decision_text="dur", decision_delay_s=0.02):
        self.texts = list(texts)
        self.final_delay_s = final_delay_s
        self.decision_text = decision_text
        self.decision_delay_s = decision_delay_s
        self.decision_calls = []  # [(ses_uzunluğu_örnek, başla, bitir)]
        self.partials_enabled = []  # her reset()'teki partials değeri
        self._decision_lock = threading.Lock()
        self._lock = threading.Lock()
        self._utt_index = 0
        self.partials = []
        self.discard_count = 0
        self.final_calls = []  # [(utt_index, start, end)]
        self._running_finals = 0
        self.max_concurrent_finals = 0
        self.closed = False
        self.on_close = None  # testler için: close() çağrıldığında çalışır

    def load(self):
        pass

    def warmup(self):
        return {"partial": 0.0, "final": 0.0}

    def feed_preroll(self, chunk):
        pass

    def feed(self, chunk):
        pass

    def reset(self, partials=True):
        with self._lock:
            self._utt_index += 1
            self.partials = []
            self.partials_enabled.append(partials)

    def transcribe_decision(self, audio):
        if not self._decision_lock.acquire(blocking=False):
            return None  # meşgul (asr_busy)
        try:
            start = time.perf_counter()
            time.sleep(self.decision_delay_s)
            self.decision_calls.append((len(audio), start, time.perf_counter()))
            return TranscriptionResult(text=self.decision_text, no_speech_prob=0.1, avg_logprob=-0.4)
        finally:
            self._decision_lock.release()

    def discard(self):
        self.discard_count += 1

    def close_utterance(self):
        with self._lock:
            return np.zeros(1600, dtype=np.float32), self._utt_index

    def transcribe_final(self, audio, utt_index):
        with self._lock:
            self._running_finals += 1
            self.max_concurrent_finals = max(self.max_concurrent_finals, self._running_finals)
            text = self.texts.pop(0) if self.texts else ""
        start = time.perf_counter()
        time.sleep(self.final_delay_s)
        end = time.perf_counter()
        with self._lock:
            self._running_finals -= 1
            self.final_calls.append((utt_index, start, end))
        if isinstance(text, BaseException):  # testler: texts içinde istisna = hata taklidi
            raise text
        return TranscriptionResult(text=text, no_speech_prob=0.0, avg_logprob=0.0)

    def finalize(self):
        audio, utt_index = self.close_utterance()
        return self.transcribe_final(audio, utt_index)

    def close(self):
        if self.on_close is not None:
            self.on_close()
        self.closed = True


class ScriptedMic:
    """Önceden belirlenmiş sayıda chunk verir (her biri arasında
    pace_s bekler), bitince KeyboardInterrupt fırlatır (Ctrl+C taklidi)."""

    def __init__(self, n_chunks: int, pace_s: float = 0.02):
        self.sample_rate = SAMPLE_RATE
        self.overflow_count = 0
        self.n_chunks = n_chunks
        self.pace_s = pace_s
        self._i = 0
        self.last_chunk_time = None

    def start(self):
        pass

    def stop(self):
        pass

    def read_chunk(self, timeout=None):
        if self._i >= self.n_chunks:
            raise KeyboardInterrupt
        time.sleep(self.pace_s)
        self._i += 1
        self.last_chunk_time = time.perf_counter()
        return self.chunk_for(self._i)

    def chunk_for(self, i: int):
        return CHUNK


class ScriptedVAD:
    """script: {chunk_no: "SPEECH_START" | "SPEECH_END"}. feed() zamanlarını
    kaydeder (ana döngünün bloklanıp bloklanmadığını ölçmek için)."""

    def __init__(self, script: dict):
        self.script = dict(script)
        self.feed_times = []
        self._n = 0
        self._in_speech = False
        self._events = []

    @property
    def in_speech(self):
        return self._in_speech

    @property
    def events(self):
        return self._events

    def feed(self, chunk):
        self.feed_times.append(time.perf_counter())
        self._n += 1
        self._events = []
        kind = self.script.get(self._n)
        if kind:
            ts = self._n * 20.0
            onset = ts - 280.0 if kind == "SPEECH_START" else None
            self._events.append(VADEvent(kind, ts, onset_ms=onset) if onset is not None else VADEvent(kind, ts))
            self._in_speech = kind == "SPEECH_START"
        return 0.0


class IgnoreStrategy(BargeInStrategy):
    name = "test_ignore"

    def __init__(self):
        self.calls = 0

    def on_user_speech_start(self):
        self.calls += 1
        return "IGNORE"

    def on_partial(self, text):
        self.calls += 1
        return "IGNORE"

    def on_user_speech_end(self):
        self.calls += 1
        return "IGNORE"


class WaitStrategy(BargeInStrategy):
    """Her hook'ta WAIT (temel sınıfın davranışı)."""

    name = "test_wait"


class Harness:
    """Controller + sahte bileşenleri bir arada tutar."""

    def __init__(self, tmpdir: Path, strategy=None, mic=None, vad=None, asr=None, llm_kwargs=None, tts_kwargs=None,
                 speaker_kwargs=None):
        self.monitor = ResourceMonitor()
        self.mic = mic or ScriptedMic(0)
        self.vad = vad or ScriptedVAD({})
        self.asr = asr or FakeASR()
        self.llm = FakeLLM(self.monitor, **(llm_kwargs or {}))
        self.tts = FakeTTS(self.monitor, **(tts_kwargs or {}))
        self.speaker = FakeSpeaker(self.monitor, **(speaker_kwargs or {}))
        self.strategy = strategy or VadOnlyStrategy()
        self.ui_lines = []
        real_logger_cls = controller_mod.SessionLogger
        with mock.patch.multiple(
            controller_mod,
            MicStream=lambda: self.mic,
            VAD=lambda: self.vad,
            StreamingASR=lambda: self.asr,
            LLM=lambda: self.llm,
            TTS=lambda: self.tts,
            SpeakerOut=lambda: self.speaker,
            create_strategy=lambda: self.strategy,
            SessionLogger=lambda sid: real_logger_cls(sid, sessions_dir=tmpdir),
        ):
            self.c = controller_mod.Controller(ui=self.ui_lines.append)

    def wait_for(self, predicate, timeout=3.0) -> bool:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            if predicate():
                return True
            time.sleep(0.002)
        return predicate()

    def join_workers(self, timeout=5.0) -> None:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            t = self.c._worker_thread
            if t is None or not t.is_alive():
                return
            t.join(timeout=0.05)

    def state(self) -> str:
        return self.c._get_state()

    def log_records(self) -> list:
        import json

        path = self.c.logger.path
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def close(self) -> None:
        """Testin sonunda: worker'ı iptal et, bekle, logu kapat."""
        if self.c._worker_thread is not None and self.c._worker_thread.is_alive():
            self.c._worker_cancel.set()
            self.speaker.stop()
            self.join_workers()
        try:
            self.c.logger.close()
        except ValueError:
            pass
