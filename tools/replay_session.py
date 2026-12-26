"""
Kayıtlı bir oturumu (results/sessions/<oturum>.wav + .jsonl) çevrimdışı
tekrar oynatır: sol kanal (mikrofon) canlıdaki chunk boyutuyla GERÇEK
VAD'dan, AYNI DecisionEngine'den ve AYNI strateji sınıflarından geçer.
Karar mantığı kopyalanmaz; bu dosyada yalnızca Controller.run()'ın chunk
başına yaptığı sıralama (VAD olayından önce gelen pencereler, ASR
planlama, uygulanan pencere) ses-akışı zamanında yeniden kurulur.

Zaman: her şey LOG SAATİNDE (elapsed_s). Mikrofonun 0. örneğinin log
saati = wav_epoch_offset_s + mic_wav_offset_s (yeni loglar); eski loglarda
ofset sol kanalın başındaki tam sıfır örneklerden, WAV epoğu 0 kabul
edilir (Controller logger'ı kaydediciden hemen önce kurar). Sanal saat:
ana döngü gecikmesi 0 kabul edilir (chunk sonu = işleme anı), bu yüzden
sonuç makinenin hızına bağlı değildir.

Asistan zaman çizelgesi (faz ve bağlam için, context.assistant_phase_at /
context_at ile): yeni loglarda turn_timeline + tts_start.sound_start_s/
duration_ms + tts_end.played_ms; eski loglarda olay zamanlarından tahmin
(kesilen cümlenin tam süresi, oturumun karakter başına süresinden).

Açık döngü: tekrar oynatılan stratejinin kararı zaman çizelgesini
DEĞİŞTİRMEZ (asistan özgün oturumdaki gibi konuşur). Özgün oturumda
asistan, denenen pencerenin kesim anından ÖNCE susturulduysa örnek
"truncated" işaretlenir: o andaki bağlam (ve asistanın konuşmaya devam
edip etmeyeceği) gerçek değildir.

ASR kaynağı (--asr): log (kayıttaki decision_asr sonucu ve zamanları;
kayıtta olmayan ASR anı planlanmamış sayılır), model (tiny, beam 1,
temperature=0; gecikme sanal: --asr-latency-ms) ya da none.

Çalıştırma:
    python tools/replay_session.py 20261225_171548
    python tools/replay_session.py 20261225_120347 --lead 0 --asr-at 300 550
    python tools/replay_session.py 20261225_171548 20261225_120347 \\
        --strategy vad_only duration --window 500 750
"""

import argparse
import csv
import io
import json
import re
import statistics
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SETTINGS
from modules.context import PHASE_LISTEN, PHASE_SPEAK, PHASE_THINKING, assistant_phase_at, context_at
from modules.decision import TRIGGER_SPEECH_END, TRIGGER_WINDOW, AsrAttempt, DecisionEngine
from modules.strategies import IGNORE, INTERRUPT, create_strategy

SESSIONS_DIR = SETTINGS.base_dir / "results" / "sessions"
REPLAY_DIR = SETTINGS.base_dir / "results" / "replay"
CLOCK_GAP_WARN_MS = 100.0  # ses/log saat farkı bunu aşarsa oturum işaretlenir
ONSET_MATCH_MS = 32.0  # tekrar/canlı onset'i en fazla bu kadar farklıysa aynı konuşma (bir VAD penceresi)
DEFAULT_MS_PER_CHAR = 70.0  # eski log, tamamlanmış cümle yoksa (tahmin)

MISSING = "missing"  # ASR denemesi yok (planlanmadı)
BUSY = "busy"  # planlandı, sonuç yok (asr_busy)


# --- oturum dosyaları ----------------------------------------------------


PARTICIPANT_SESSION = re.compile(r"^([KE]\d{2,3})-")  # deney oturumu: <kod>-<aşama>-<zaman>


def _enc(path: Path) -> Path:
    return Path(f"{path}.enc")


def is_encrypted_stem(stem: Path) -> bool:
    """Oturum yalnızca şifreli mi (deney modu, results/deney/<kod>/)?"""
    return not Path(stem).with_suffix(".jsonl").exists() and _enc(Path(stem).with_suffix(".jsonl")).exists()


def resolve_stem(arg: str) -> Path:
    """'20261225_171548', 'K01-A-20261226_101500', '.../x.jsonl', '.wav' ya da
    '.jsonl.enc' -> uzantısız yol. Deney oturumları EXPERIMENT_DIR/<kod>/ altında."""
    path = Path(arg[:-4] if arg.endswith(".enc") else arg)
    if path.suffix in (".jsonl", ".wav"):
        path = path.with_suffix("")
    if not path.parent.parts or str(path.parent) == ".":
        m = PARTICIPANT_SESSION.match(path.name)
        candidate = (SETTINGS.experiment_dir / m.group(1) / path.name) if m else SESSIONS_DIR / path.name
        jsonl = candidate.with_suffix(".jsonl")
        if jsonl.exists() or _enc(jsonl).exists():
            return candidate
    return path


TRUNCATED: set = set()  # sonu yarım kalmış şifreli dosyalar (çözümlenmiş yol)


def was_truncated(stem: Path) -> bool:
    stem = Path(stem)
    return any(str(_enc(stem.with_suffix(x)).resolve()) in TRUNCATED for x in (".jsonl", ".wav"))


def _note_cut(path: Path, cut: bool) -> None:
    if cut:
        TRUNCATED.add(str(Path(path).resolve()))
        print(f"UYARI: {path} sonu yarım kalmış (çökme/elektrik kesintisi); son kayıtlar yok", file=sys.stderr)


def load_events(path: Path) -> list:
    """JSONL; dosya yoksa ve <yol>.enc varsa şifreli kaydı açar (parola: SDS_PAROLA ya da sorulur)."""
    path = Path(path)
    if not path.exists() and _enc(path).exists():
        from modules import secure_store as ss

        events, _bad, cut = ss.vault_for(_enc(path)).read_jsonl(_enc(path))
        _note_cut(_enc(path), cut)
        return events
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_wav(path: Path) -> tuple:
    """Stereo 16-bit WAV -> (sol int16, sağ int16, sample_rate). Şifreli WAV
    bellekte açılır, diske açık yazılmaz."""
    path = Path(path)
    source = str(path)
    if not path.exists() and _enc(path).exists():
        from modules import secure_store as ss

        data, cut = ss.vault_for(_enc(path)).read_bytes(_enc(path))
        _note_cut(_enc(path), cut)
        source = io.BytesIO(data)
    with wave.open(source, "rb") as w:
        if w.getnchannels() != 2 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: 16-bit stereo WAV bekleniyor")
        sr = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, 2)
    return pcm[:, 0].copy(), pcm[:, 1].copy(), sr


def session_start_record(events: list) -> dict:
    return next((e for e in events if e.get("event") == "session_start"), {})


# --- ayarlar -------------------------------------------------------------


@dataclass
class ReplayConfig:
    windows_ms: tuple
    decision_window_ms: float
    lead_ms: float
    asr_at_ms: tuple
    asr_preroll_ms: float
    min_duration_ms: float
    vad_threshold: float
    vad_min_speech_ms: float
    vad_min_silence_ms: float
    chunk_samples: int
    sample_rate: int
    sources: dict = field(default_factory=dict)  # alan -> "cli" | "log" | "config"

    def label(self) -> str:
        return (
            f"W{_fmt(self.decision_window_ms)} lead{_fmt(self.lead_ms)} "
            f"asr{'/'.join(_fmt(a) for a in self.asr_at_ms)} min{_fmt(self.min_duration_ms)}"
        )


def _fmt(x: float) -> str:
    return f"{float(x):g}"


def session_config(start: dict, overrides: dict) -> ReplayConfig:
    """Her alan: komut satırı > session_start > config.py varsayılanı."""
    vad = start.get("vad") or {}
    sr = int(start.get("sample_rate") or SETTINGS.sample_rate)
    candidates = {
        "windows_ms": (start.get("decision_windows_ms"), SETTINGS.decision_windows_ms),
        "decision_window_ms": (start.get("barge_in_decision_window_ms"), SETTINGS.barge_in_decision_window_ms),
        "lead_ms": (start.get("barge_in_decision_lead_ms"), SETTINGS.barge_in_decision_lead_ms),
        "asr_at_ms": (start.get("decision_asr_at_ms"), SETTINGS.decision_asr_at_ms),
        "asr_preroll_ms": (start.get("decision_asr_preroll_ms"), SETTINGS.decision_asr_preroll_ms),
        "min_duration_ms": (start.get("barge_in_min_duration_ms"), SETTINGS.barge_in_min_duration_ms),
        "vad_threshold": (vad.get("threshold"), SETTINGS.vad_threshold),
        "vad_min_speech_ms": (vad.get("min_speech_ms"), SETTINGS.vad_min_speech_ms),
        "vad_min_silence_ms": (vad.get("min_silence_ms"), SETTINGS.vad_min_silence_ms),
        "chunk_samples": (start.get("chunk_samples"), int(sr * SETTINGS.audio_chunk_ms / 1000)),
    }
    values, sources = {}, {}
    for name, (from_log, default) in candidates.items():
        if overrides.get(name) is not None:
            values[name], sources[name] = overrides[name], "cli"
        elif from_log is not None:
            values[name], sources[name] = from_log, "log"
        else:
            values[name], sources[name] = default, "config"
    cfg = ReplayConfig(
        windows_ms=tuple(sorted(float(w) for w in values["windows_ms"])),
        decision_window_ms=float(values["decision_window_ms"]),
        lead_ms=float(values["lead_ms"]),
        asr_at_ms=tuple(sorted(float(a) for a in values["asr_at_ms"])),
        asr_preroll_ms=float(values["asr_preroll_ms"]),
        min_duration_ms=float(values["min_duration_ms"]),
        vad_threshold=float(values["vad_threshold"]),
        vad_min_speech_ms=float(values["vad_min_speech_ms"]),
        vad_min_silence_ms=float(values["vad_min_silence_ms"]),
        chunk_samples=int(values["chunk_samples"]),
        sample_rate=sr,
        sources=sources,
    )
    if cfg.decision_window_ms not in cfg.windows_ms:
        cfg.windows_ms = tuple(sorted(cfg.windows_ms + (cfg.decision_window_ms,)))
    if not 0 <= cfg.lead_ms < min(cfg.windows_ms):
        raise ValueError(f"lead {cfg.lead_ms} 0 ile en küçük pencere arasında olmalı")
    return cfg


# --- ses/log hizası ----------------------------------------------------


@dataclass
class Alignment:
    offset_samples: int  # mikrofonun 0. örneğinin WAV indeksi
    offset_source: str  # "log" | "zeros"
    mic0_log_s: float  # mikrofonun 0. örneğinin log saati
    epoch_source: str  # "log" | "assumed_0"

    def wall(self, audio_ms: float) -> float:
        return self.mic0_log_s + audio_ms / 1000.0


def leading_zero_samples(left: np.ndarray) -> int:
    nonzero = np.flatnonzero(left != 0)
    return int(nonzero[0]) if len(nonzero) else len(left)


def align(start: dict, left: np.ndarray, sample_rate: int) -> Alignment:
    if start.get("mic_wav_offset_samples") is not None:
        offset, offset_source = int(start["mic_wav_offset_samples"]), "log"
    else:
        offset, offset_source = leading_zero_samples(left), "zeros"
    if start.get("wav_epoch_offset_s") is not None:
        epoch, epoch_source = float(start["wav_epoch_offset_s"]), "log"
    else:
        epoch, epoch_source = 0.0, "assumed_0"
    return Alignment(offset, offset_source, epoch + offset / sample_rate, epoch_source)


def clock_residuals_ms(events: list, alignment: Alignment) -> list:
    """vad_event'lerin log zamanı - (mikrofon saatinden beklenen zaman).
    Canlı ana döngü gecikmesi kadar (birkaç ms .. bir chunk) pozitif olmalı."""
    return [
        (e["elapsed_s"] - alignment.wall(e["audio_ms"])) * 1000.0
        for e in events
        if e.get("event") == "vad_event" and e.get("audio_ms") is not None
    ]


def session_warnings(events: list, residuals_ms: list) -> list:
    """Oturumun güvenilirlik uyarıları: mic_overflow (kayıp örnek: sonraki
    tüm ses/log hizası kayar) ve ses/log saat farkı > CLOCK_GAP_WARN_MS."""
    out = []
    overflow = sum(int(e.get("new") or 1) for e in events if e.get("event") == "mic_overflow")
    if overflow:
        out.append(f"mic_overflow={overflow}")
    worst = max((abs(r) for r in residuals_ms), default=0.0)
    if worst > CLOCK_GAP_WARN_MS:
        out.append(f"clock_gap_ms={worst:.0f}")
    return out


# --- asistan zaman çizelgesi -------------------------------------------


@dataclass
class Timeline:
    turns: list  # context.py biçimi
    segments: list
    interrupted: set  # özgün oturumda kullanıcı kesintisiyle biten tur id'leri
    exact: bool  # True: logdaki canlı zaman çizelgesi; False: eski log tahmini
    notes: list = field(default_factory=list)

    def turn_at(self, t: float):
        """t anını içeren tur (yoksa t'de çalan cümlenin turu)."""
        for turn in reversed(self.turns):
            if turn["start_s"] <= t and (turn["end_s"] is None or t < turn["end_s"]):
                return turn
        by_id = {turn["id"]: turn for turn in self.turns}
        for seg in self.segments:
            end_s = seg["end_s"] if seg["end_s"] is not None else by_id.get(seg["turn"], {}).get("end_s")
            if seg["start_s"] <= t and (end_s is None or t < end_s):
                return by_id.get(seg["turn"])
        return None


def build_timeline(events: list, alignment: Alignment) -> Timeline:
    if any(e.get("event") == "turn_timeline" for e in events):
        return _timeline_exact(events)
    return _timeline_estimated(events, alignment)


def _timeline_exact(events: list) -> Timeline:
    turns, segments, open_seg = [], [], None
    interrupt_times = [e["interrupt_at_s"] for e in events if e.get("event") == "interrupt" and "interrupt_at_s" in e]
    for e in events:
        kind = e.get("event")
        if kind == "turn_timeline":
            turns.append({"id": e["utt"], "start_s": e["start_s"], "end_s": e["end_s"]})
        elif kind == "tts_start" and "sound_start_s" in e:
            open_seg = {
                "turn": e.get("utt"),
                "text": e["text"],
                "start_s": e["sound_start_s"],
                "duration_ms": e["duration_ms"],
                "end_s": None,
                "completed": False,
            }
            segments.append(open_seg)
        elif kind == "tts_end" and open_seg is not None:
            open_seg["end_s"] = open_seg["start_s"] + e.get("played_ms", open_seg["duration_ms"]) / 1000.0
            open_seg["completed"] = bool(e.get("completed", True))
            open_seg = None
    turns.sort(key=lambda t: t["start_s"])
    interrupted = {
        t["id"] for t in turns if t["end_s"] is not None and any(abs(t["end_s"] - x) < 0.0015 for x in interrupt_times)
    }
    return Timeline(turns, segments, interrupted, exact=True)


def _timeline_estimated(events: list, alignment: Alignment) -> Timeline:
    """Eski log: tur başı = SPEECH_END'in ses anı, bitişi = kesinti anı
    (interrupt.elapsed - cutoff) ya da turn_end; cümle = tts_start..tts_end."""
    notes = ["eski log: zaman çizelgesi olay zamanlarından tahmin edildi (±birkaç ms)"]
    speech_end_ms = {}
    turns, segments = [], []
    interrupted = set()
    by_id = {}
    worker_turn = None
    open_seg = None
    interrupt_times = [
        e["elapsed_s"] - (e.get("cutoff_ms") or 0.0) / 1000.0 for e in events if e.get("event") == "interrupt"
    ]
    for e in events:
        kind = e.get("event")
        if kind == "vad_event" and e.get("kind") == "SPEECH_END":
            speech_end_ms[e.get("utt")] = e.get("audio_ms")
        elif kind in ("asr_final", "asr_error") and e.get("utt") is not None:
            utt = e["utt"]
            start = alignment.wall(speech_end_ms[utt]) if speech_end_ms.get(utt) is not None else e["elapsed_s"]
            turn = {"id": utt, "start_s": start, "end_s": None}
            turns.append(turn)
            by_id[utt] = turn
            worker_turn = turn
            if kind == "asr_error" or not str(e.get("text", "")).strip():
                if turn["end_s"] is None:
                    turn["end_s"] = e["elapsed_s"]  # boş metin/hata: worker hemen biter
                worker_turn = None
        elif kind == "tts_start" and worker_turn is not None:
            open_seg = {
                "turn": worker_turn["id"],
                "text": e["text"],
                "start_s": e["elapsed_s"],
                "duration_ms": None,
                "end_s": None,
                "completed": True,
            }
            segments.append(open_seg)
        elif kind == "tts_end" and open_seg is not None:
            open_seg["end_s"] = e["elapsed_s"]
            open_seg = None
        elif kind == "turn_end" and worker_turn is not None:
            # Kesilen tur: bitiş = kesinti anı (interrupt.elapsed - cutoff_ms).
            # Worker'ın turn_end'i ana thread'in interrupt kaydından ÖNCE
            # yazılabildiği için eşleşme reason="user" ile yapılır.
            end = e["elapsed_s"]
            cuts = [x for x in interrupt_times if worker_turn["start_s"] <= x <= e["elapsed_s"] + 0.6]
            # reason alanından önceki loglarda yalnızca interrupted=true var;
            # kapanış (Ctrl+C) da interrupted=true yazdığı için orada bir
            # interrupt kaydı da aranır.
            by_user = e.get("reason") == "user" or (e.get("reason") is None and e.get("interrupted") and cuts)
            if e.get("reason") is None and e.get("interrupted") and not cuts:
                notes.append(f"tur {worker_turn['id']}: interrupted=true ama kesinti kaydı yok (kapanış sayıldı)")
            if by_user:
                interrupted.add(worker_turn["id"])
                if cuts:
                    end = min(cuts)
                else:
                    notes.append(f"tur {worker_turn['id']}: kesinti anı bulunamadı, turn_end kullanıldı")
            if worker_turn["end_s"] is None or end < worker_turn["end_s"]:
                worker_turn["end_s"] = end
            worker_turn = None
    rates = []
    for seg in segments:
        turn = by_id[seg["turn"]]
        cut = turn["id"] in interrupted and seg["end_s"] is not None and seg["end_s"] > turn["end_s"]
        if seg["end_s"] is not None and not cut:
            seg["duration_ms"] = (seg["end_s"] - seg["start_s"]) * 1000.0
            if seg["text"]:
                rates.append(seg["duration_ms"] / len(seg["text"]))
        else:
            seg["completed"] = False
    ms_per_char = statistics.median(rates) if rates else DEFAULT_MS_PER_CHAR
    for seg in segments:
        if seg["duration_ms"] is None:
            seg["duration_ms"] = max(1.0, len(seg["text"]) * ms_per_char)
            notes.append(f"kesilen cümlenin süresi tahmin ({ms_per_char:.0f} ms/karakter): {seg['text'][:40]!r}")
    turns.sort(key=lambda t: t["start_s"])
    return Timeline(turns, segments, interrupted, exact=False, notes=notes)


# --- canlı oturumun konuşmaları ---------------------------------------


def live_utterances(events: list) -> dict:
    """utt -> {onset_ms, start_ms, decision, source, ...} (canlı log)."""
    utts = {}
    # decision olayından önceki loglar: karar yalnızca barge_in_decision'da
    # (utt'siz); son SPEECH_START'ın konuşmasına bağlanır.
    legacy = not any(e.get("event") == "decision" for e in events)
    legacy_sources = {"on_user_speech_start": "speech_start", "on_user_speech_end": "speech_end", "on_partial": "partial"}
    last_utt = None
    for e in events:
        kind = e.get("event")
        if (
            legacy
            and kind == "barge_in_decision"
            and e.get("decision") in ("INTERRUPT", "IGNORE")
            and (e.get("utt") if e.get("utt") is not None else last_utt) in utts
        ):
            u = utts[e.get("utt") if e.get("utt") is not None else last_utt]
            if u["decision"] is None:
                u.update(decision=e["decision"], source=legacy_sources.get(e.get("hook"), e.get("hook")))
            continue
        if kind == "vad_event" and e.get("kind") == "SPEECH_START" and e.get("utt") is not None:
            last_utt = e["utt"]
            utts[e["utt"]] = {
                "utt": e["utt"],
                "onset_ms": e.get("onset_ms"),
                "start_ms": e.get("audio_ms"),
                "decision": None,
                "source": None,
                "phase": None,
                "voiced_ms": None,
                "latency_ms": None,
                "assistant_finished": False,
            }
        elif kind == "decision" and e.get("utt") in utts:
            u = utts[e["utt"]]
            u.update(
                decision=e.get("decision"),
                source=e.get("source"),
                phase=e.get("phase"),
                voiced_ms=e.get("voiced_ms"),
                latency_ms=e.get("decision_latency_ms"),
            )
        elif kind == "assistant_finished" and e.get("utt") in utts:
            utts[e["utt"]]["assistant_finished"] = True
            if e.get("revoked_decision"):
                utts[e["utt"]]["decision"] = None
    return utts


def speak_onsets(events: list, timeline: Timeline, alignment: Alignment) -> list:
    """Asistan sesi FİİLEN çalarken başlayan (onset fazı SPEAK) canlı
    konuşmalar -- etiketleme aracının örnek listesi."""
    out = []
    for u in sorted(live_utterances(events).values(), key=lambda u: u["utt"]):
        if u["onset_ms"] is None:
            continue
        t = alignment.wall(u["onset_ms"])
        if assistant_phase_at(timeline.turns, timeline.segments, t) == PHASE_SPEAK:
            out.append(u)
    return out


# --- VAD izi (oturum başına bir kez) ------------------------------------


@dataclass
class ChunkTrace:
    start: int  # mikrofon örnek indeksi
    end: int
    window_probs: list
    events: list  # [(kind, timestamp_ms, onset_ms)]


def make_vad(cfg: ReplayConfig):
    from modules.vad import VAD

    return VAD(threshold=cfg.vad_threshold, min_speech_ms=cfg.vad_min_speech_ms, min_silence_ms=cfg.vad_min_silence_ms)


def run_vad(mic: np.ndarray, cfg: ReplayConfig, vad_factory=make_vad) -> list:
    """Sol kanalı canlıdaki chunk boyutuyla gerçek VAD'dan geçirir (son
    eksik chunk atılır: canlıda chunk'lar hep tam boydadır)."""
    vad = vad_factory(cfg)
    trace = []
    n = cfg.chunk_samples
    for start in range(0, len(mic) - n + 1, n):
        vad.feed(mic[start : start + n])
        trace.append(
            ChunkTrace(
                start,
                start + n,
                list(vad.window_probs),
                [(ev.kind, ev.timestamp_ms, ev.onset_ms) for ev in vad.events],
            )
        )
    return trace


# --- ASR kaynakları ------------------------------------------------------


class NoAsr:
    name = "none"

    def bind(self, replay_utt, live_utt) -> None:
        pass

    def attempt(self, at_ms, audio, started_s):
        return MISSING


class LogAsr:
    """Kayıttaki decision_asr sonuçları (metin ve log saatindeki başlangıç/
    bitiş). Tekrar konuşması canlı konuşmayla onset'ten eşleşmezse ya da
    kayıtta o ASR anı yoksa denenmemiş sayılır."""

    name = "log"

    def __init__(self, events: list):
        self._records = {}
        for e in events:
            if e.get("event") == "decision_asr":
                self._records[(e.get("utt"), float(e.get("at_ms")))] = e
        self._live_utt = None

    def bind(self, replay_utt, live_utt) -> None:
        self._live_utt = live_utt

    def attempt(self, at_ms, audio, started_s):
        rec = self._records.get((self._live_utt, float(at_ms)))
        if rec is None:
            return MISSING
        if rec.get("text") is None or rec.get("end_s") is None:
            return BUSY
        return AsrAttempt(
            at_ms=float(at_ms),
            text=rec["text"],
            no_speech_prob=rec.get("no_speech_prob") or 0.0,
            avg_logprob=rec.get("avg_logprob") or 0.0,
            transcribe_ms=rec.get("transcribe_ms") or 0.0,
            started_s=rec["start_s"],
            finished_s=rec["end_s"],
        )


SLOW_ASR_FACTOR = 1.5  # ölçülen transcribe süresi varsayılan gecikmenin bu katını aşarsa uyarı


class ModelAsr:
    """Tiny'yi canlıdaki AYNI çağrıyla (ASR.transcribe_partial) bu makinede
    çalıştırır; sonucun hazır olma anı SANAL: başlangıç + latency_ms. Ölçülen
    süre latency_ms'in SLOW_ASR_FACTOR katını aşarsa uyarı yazılır (sabit
    gecikme varsayımı 20261226_165210'daki 616 ms'lik "Hıhıhı" döngüsünü
    gizlemişti; canlıda bu sonuç pencereye yetişmez)."""

    name = "model"

    def __init__(self, latency_ms: float, sample_rate: int, transcribe=None, model_size: str | None = None):
        self.latency_ms = float(latency_ms)
        self.sample_rate = sample_rate
        if transcribe is None:
            from modules.asr import ASR

            asr = ASR(model_size=model_size or SETTINGS.asr_partial_model)

            def transcribe(audio):
                return asr.transcribe_partial(audio, sample_rate)

            transcribe(np.zeros(sample_rate, dtype=np.float32))  # ısınma: ilk (soğuk) çağrı yavaş uyarısı vermesin

        self._transcribe = transcribe
        self.warnings = []  # yavaş transcribe uyarıları
        self._utt = None

    def bind(self, replay_utt, live_utt) -> None:
        self._utt = replay_utt

    def attempt(self, at_ms, audio, started_s):
        t0 = time.perf_counter()
        result = self._transcribe(audio)
        measured_ms = (time.perf_counter() - t0) * 1000.0
        if measured_ms > SLOW_ASR_FACTOR * self.latency_ms:
            msg = (f"UYARI: karar tiny'si yavaş: utt {self._utt}, {at_ms:g} ms anı: ölçülen {measured_ms:.0f} ms > "
                   f"{SLOW_ASR_FACTOR:g} x varsayılan {self.latency_ms:g} ms (canlıda pencereye yetişmeyebilir); "
                   f"metin {result.text[:40]!r}")
            self.warnings.append(msg)
            print(msg, file=sys.stderr)
        return AsrAttempt(
            at_ms=float(at_ms),
            text=result.text,
            no_speech_prob=result.no_speech_prob,
            avg_logprob=result.avg_logprob,
            transcribe_ms=self.latency_ms,
            started_s=started_s,
            finished_s=started_s + self.latency_ms / 1000.0,
        )


# --- tekrar oynatma ------------------------------------------------------


def make_strategy(name: str, cfg: ReplayConfig, model_dir=None):
    """model_dir: Y3/Y5 modeli (None: config BARGE_IN_MODEL_DIR)."""
    strategy = create_strategy(name, model_dir=model_dir, required_windows=(cfg.decision_window_ms,))
    if hasattr(strategy, "min_duration_ms"):
        strategy.min_duration_ms = float(cfg.min_duration_ms)
    return strategy


def match_live(live: list, onset_ms: float, used: set):
    """Bire bir eşleşme: henüz kullanılmamış, onset'i en yakın canlı konuşma
    (fark en fazla ONSET_MATCH_MS); bulunursa used'a eklenir."""
    candidates = [u for u in live if u["utt"] not in used and abs(u["onset_ms"] - onset_ms) <= ONSET_MATCH_MS + 1e-6]
    best = min(candidates, key=lambda u: (abs(u["onset_ms"] - onset_ms), u["utt"]), default=None)
    if best is not None:
        used.add(best["utt"])
    return best


class _Replayer:
    """Controller.run()'ın karar akışının ses-akışı zamanındaki karşılığı
    (karar: DecisionEngine + strateji; faz/bağlam: context.py)."""

    def __init__(self, mic, trace, timeline, alignment, cfg, strategy_name, asr, live, on_snapshot=None,
                 model_dir=None):
        self.mic = mic
        # on_snapshot(row, window_ms, snapshot): her pencere snapshot'ı (ör.
        # tools/train_classifier.py özellik çıkarmak için). Kararı etkilemez.
        self.on_snapshot = on_snapshot
        self.trace = trace
        self.timeline = timeline
        self.alignment = alignment
        self.cfg = cfg
        self.strategy = make_strategy(strategy_name, cfg, model_dir)
        self.asr = asr
        self.live = sorted((u for u in live.values() if u["onset_ms"] is not None), key=lambda u: u["onset_ms"])
        self.used_live = set()
        self.engine = DecisionEngine(
            cfg.sample_rate,
            windows_ms=cfg.windows_ms,
            vad_threshold=cfg.vad_threshold,
            asr_at_ms=cfg.asr_at_ms,
            lead_ms=cfg.lead_ms,
        )
        self.rows = []
        self.utt = 0
        self.row = None
        self.mode = None  # "pending" | "decided" | "finished" | None
        self.turn = None
        self.now = 0.0
        self.asr_scheduled = set()

    # yardımcılar
    def _ms(self, samples: int) -> float:
        return samples / self.cfg.sample_rate * 1000.0

    def _natural_end(self):
        """Özgün oturumda tur KENDİLİĞİNDEN bittiyse bitiş anı (kesintiyle
        bittiyse None: tekrar oynatmada asistan konuşmaya devam ediyor sayılır)."""
        if self.turn is None or self.turn["id"] in self.timeline.interrupted:
            return None
        return self.turn["end_s"]

    def _assistant_done(self, t: float) -> bool:
        end = self._natural_end()
        return end is not None and end <= t

    def _truncated(self, t: float) -> bool:
        """Özgün oturumda asistan t'den ÖNCE susturuldu mu."""
        return (
            self.turn is not None
            and self.turn["id"] in self.timeline.interrupted
            and self.turn["end_s"] is not None
            and self.turn["end_s"] < t
        )

    def run(self) -> list:
        for chunk in self.trace:
            end_ms = self._ms(chunk.end)
            self.now = self.alignment.wall(end_ms)
            self.engine.push_audio(self.mic[chunk.start : chunk.end], self.now)
            for window_end_ms, p in chunk.window_probs:
                self.engine.push_vad(window_end_ms, p)
            for kind, ts, onset in chunk.events:
                self._advance(upto_ms=ts)
                if kind == "SPEECH_START":
                    self.utt += 1
                    self._speech_start(ts, onset)
                else:
                    self._speech_end()
            self._advance()
        if self.row is not None:
            self._close("session_end")
        return self.rows

    def _new_row(self, onset_ms, start_ms, phase):
        live = match_live(self.live, onset_ms, self.used_live)
        self.asr.bind(self.utt, live["utt"] if live else None)
        return {
            "utt": self.utt,
            "live_utt": live["utt"] if live else None,
            "onset_ms": round(onset_ms, 1),
            "live_onset_ms": live["onset_ms"] if live else None,
            "onset_diff_ms": round(onset_ms - live["onset_ms"], 1) if live else None,
            "start_ms": round(start_ms, 1),
            "phase": phase,
            "outcome": None,
            "decision": None,
            "source": None,
            "decision_window_ms": None,
            "decision_latency_ms": None,
            "voiced_ms": None,
            "asr_text": None,
            "asr_reason": None,
            "truncated": False,
            "context_spoken": None,
            "windows": {},
            "live_decision": live["decision"] if live else None,
            "live_source": live["source"] if live else None,
            "live_voiced_ms": live["voiced_ms"] if live else None,
            "live_assistant_finished": live["assistant_finished"] if live else None,
            # Rapor için canlı gecikme: onset'ten (callback saati) kararın
            # işlendiği ana, ana döngü gecikmesi DAHİL (decision_latency_ms).
            "live_decision_latency_ms": live["latency_ms"] if live else None,
            "p_interruption": None,  # Y3/Y5: uygulanan penceredeki olasılık ve eşik
            "model_threshold": None,
        }

    def _speech_start(self, start_ms, onset_ms):
        if self.row is not None:
            self._close("next_onset")
        onset_t = self.alignment.wall(onset_ms)
        phase = assistant_phase_at(self.timeline.turns, self.timeline.segments, onset_t)
        self.row = self._new_row(onset_ms, start_ms, phase)
        self.turn = self.timeline.turn_at(onset_t) if phase != PHASE_LISTEN else None
        self.mode = None
        self.asr_scheduled = set()
        if phase == PHASE_LISTEN:
            self.row["outcome"] = "listen"
            return
        if self._assistant_done(self.now):
            self.row["outcome"] = "assistant_finished"
            return
        if phase == PHASE_THINKING:
            self._decide(INTERRUPT, "pre_audio", None, start_ms, self.alignment.wall(start_ms))
            return
        self.engine.begin(self.utt, onset_ms, start_ms=start_ms)
        self.mode = "pending"
        decision = self.strategy.on_user_speech_start()
        if decision in (INTERRUPT, IGNORE):
            self._decide(decision, "speech_start", None, start_ms, self.alignment.wall(start_ms))

    def _decide(self, decision, source, snapshot, at_ms, at_t):
        row = self.row
        row.update(
            outcome="decision",
            decision=decision,
            source=source,
            decision_latency_ms=round(at_ms - (self.engine.onset_ms if self.engine.active else row["onset_ms"]), 1),
            truncated=self._truncated(at_t),
        )
        if snapshot is not None:
            row.update(
                decision_window_ms=round(snapshot.window_ms, 1),
                voiced_ms=round(snapshot.voiced_ms, 1),
                asr_text=snapshot.asr.text if snapshot.asr else None,
                asr_reason=snapshot.asr_reason,
                context_spoken=snapshot.context.current_spoken,
            )
        self.mode = "decided"

    def _advance(self, upto_ms=None):
        if not self.engine.active:
            return
        if self.mode == "pending" and self._assistant_done(self.now):
            self.row["outcome"] = "assistant_finished"
            self.mode = "finished"
        if self.mode == "pending":
            self._schedule_asr()
        for window_ms in self.engine.due_windows(upto_ms):
            self._evaluate(window_ms, TRIGGER_WINDOW)

    def _schedule_asr(self):
        onset = self.engine.onset_ms
        for at_ms in self.engine.asr_at_ms:
            if at_ms in self.asr_scheduled or onset + at_ms > self.engine.audio_ms + 1e-6:
                continue
            self.asr_scheduled.add(at_ms)
            audio = self.engine.audio_between(onset - self.cfg.asr_preroll_ms, onset + at_ms)
            result = self.asr.attempt(at_ms, audio, self.now)
            if result is MISSING:
                continue
            self.engine.mark_asr_scheduled(at_ms)
            if result is not BUSY:
                self.engine.add_asr(result)

    def _evaluate(self, window_ms, trigger):
        end_ms = min(self.engine.cut_ms(window_ms), self.engine.audio_ms)
        t_cut = self.alignment.wall(end_ms)
        snapshot = self.engine.snapshot(
            window_ms, context_at(self.timeline.turns, self.timeline.segments, t_cut), trigger=trigger
        )
        decision = self.strategy.on_window(snapshot)
        if trigger == TRIGGER_WINDOW and self.on_snapshot is not None:
            self.on_snapshot(self.row, window_ms, snapshot)
        details = getattr(self.strategy, "last_details", None)
        if details is not None and (trigger == TRIGGER_SPEECH_END or window_ms == self.cfg.decision_window_ms):
            self.row["p_interruption"] = details.get("p_interruption")
            self.row["model_threshold"] = details.get("threshold")
        if trigger == TRIGGER_WINDOW:
            self.row["windows"][window_ms] = {
                "decision": decision,
                "voiced_ms": round(snapshot.voiced_ms, 1),
                "truncated": self._truncated(t_cut),
            }
        selected = trigger == TRIGGER_SPEECH_END or window_ms == self.cfg.decision_window_ms
        if not (selected and self.mode == "pending"):
            return
        if self._assistant_done(self.now):
            self.row["outcome"] = "assistant_finished"
            self.mode = "finished"
            return
        if decision not in (INTERRUPT, IGNORE):
            decision = INTERRUPT  # canlıdaki invalid_decision kuralı
        self._decide(decision, trigger, snapshot, end_ms, t_cut)

    def _speech_end(self):
        if self.row is None:
            return
        if self.mode == "pending" and self._assistant_done(self.now):
            self.row["outcome"] = "assistant_finished"
            self.mode = "finished"
        elif self.mode == "pending" and self.engine.active:
            self._evaluate(self.cfg.decision_window_ms, TRIGGER_SPEECH_END)
        self._close("speech_end")

    def _close(self, reason):
        if self.row["outcome"] is None:
            self.row["outcome"] = "no_decision"
        self.row["closed_by"] = reason
        self.engine.end()
        self.rows.append(self.row)
        self.row = None
        self.mode = None
        self.turn = None


@dataclass
class SessionData:
    stem: Path
    events: list
    left: np.ndarray  # tüm sol kanal (int16)
    sample_rate: int
    start: dict
    alignment: Alignment
    timeline: Timeline
    live: dict
    _mic: np.ndarray | None = None

    @property
    def name(self) -> str:
        return self.stem.name

    @property
    def mic(self) -> np.ndarray:
        """Mikrofon sesi (WAV'daki ofsetten sonrası), canlıdaki gibi float32
        [-1, 1] (WAV int16 = float * 32767, bkz. controller._write_stereo_wav)."""
        if self._mic is None:
            self._mic = self.left[self.alignment.offset_samples :].astype(np.float32) / 32767.0
        return self._mic


def load_session(stem: Path) -> SessionData:
    events = load_events(stem.with_suffix(".jsonl"))
    left, _right, sr = load_wav(stem.with_suffix(".wav"))
    start = session_start_record(events)
    alignment = align(start, left, sr)
    return SessionData(
        stem, events, left, sr, start, alignment, build_timeline(events, alignment), live_utterances(events)
    )


def compare_onsets(rows: list, live: dict) -> dict:
    """Tekrar onset'lerini canlı onset'lerle karşılaştırır."""
    matched = [r for r in rows if r["live_utt"] is not None]
    diffs = [abs(r["onset_diff_ms"]) for r in matched]
    used = {r["live_utt"] for r in matched}
    live_onsets = [u["onset_ms"] for u in live.values() if u["onset_ms"] is not None]

    def nearest(onset, others):
        return round(min((abs(onset - o) for o in others), default=float("nan")), 1)

    return {
        "replay": len(rows),
        "live": len([u for u in live.values() if u["onset_ms"] is not None]),
        "matched": len(matched),
        "max_abs_diff_ms": max(diffs) if diffs else None,
        # [(id, en yakın karşı onset'e fark ms)]
        "live_unmatched": [
            (u, nearest(live[u]["onset_ms"], [r["onset_ms"] for r in rows]))
            for u in sorted(live)
            if u not in used and live[u]["onset_ms"] is not None
        ],
        "replay_unmatched": [(r["utt"], nearest(r["onset_ms"], live_onsets)) for r in rows if r["live_utt"] is None],
    }


def replay_session(
    session: SessionData, cfg: ReplayConfig, strategy: str, asr, trace=None, on_snapshot=None, model_dir=None
) -> list:
    trace = trace if trace is not None else run_vad(session.mic, cfg)
    replayer = _Replayer(
        session.mic, trace, session.timeline, session.alignment, cfg, strategy, asr, session.live, on_snapshot,
        model_dir,
    )
    rows = replayer.run()
    model = getattr(replayer.strategy, "model_dir", None)
    warnings = ";".join(session_warnings(session.events, clock_residuals_ms(session.events, session.alignment)))
    for row in rows:
        row.update(
            session_warnings=warnings,
            live_strategy=session.start.get("strategy"),
            session=session.name,
            strategy=strategy,
            applied_window_ms=cfg.decision_window_ms,
            lead_ms=cfg.lead_ms,
            asr_at_ms="/".join(_fmt(a) for a in cfg.asr_at_ms),
            min_duration_ms=cfg.min_duration_ms,
            asr_source=asr.name,
            model=Path(model).name if model is not None else "",
        )
    return rows


# --- çıktı ---------------------------------------------------------------

CSV_FIELDS = [
    "session",
    "strategy",
    "model",
    "applied_window_ms",
    "lead_ms",
    "asr_at_ms",
    "min_duration_ms",
    "asr_source",
    "utt",
    "live_utt",
    "onset_ms",
    "live_onset_ms",
    "onset_diff_ms",
    "start_ms",
    "phase",
    "outcome",
    "decision",
    "source",
    "decision_window_ms",
    "decision_latency_ms",
    "voiced_ms",
    "asr_text",
    "asr_reason",
    "truncated",
    "context_spoken",
    "live_decision",
    "live_source",
    "live_voiced_ms",
    "live_assistant_finished",
    "live_strategy",
    "live_decision_latency_ms",
    "closed_by",
    "session_warnings",
    "p_interruption",
    "model_threshold",
]


TEXT_FIELDS = ("asr_text", "context_spoken")  # katılımcı oturumunda çıktıya yazılmaz


def write_csv(rows: list, windows_ms: tuple, path: Path, redact_text: bool = False) -> None:
    """redact_text: şifreli (katılımcı) oturumun metinleri açık CSV'ye yazılmaz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    window_fields = [f"w{_fmt(w)}_{k}" for w in windows_ms for k in ("decision", "voiced_ms", "truncated")]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS + window_fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            out = {k: row.get(k) for k in CSV_FIELDS}
            if redact_text:
                out.update({k: "" for k in TEXT_FIELDS})
            for w in windows_ms:
                info = row["windows"].get(w, {})
                for k in ("decision", "voiced_ms", "truncated"):
                    out[f"w{_fmt(w)}_{k}"] = info.get(k)
            writer.writerow(out)


def output_path(out_dir: Path, session: str, strategy: str, cfg: ReplayConfig, asr_name: str, model: str = "") -> Path:
    strategy = f"{strategy}-{model}" if model else strategy
    tag = (
        f"{session}__{strategy}__w{_fmt(cfg.decision_window_ms)}_lead{_fmt(cfg.lead_ms)}"
        f"_asr{'-'.join(_fmt(a) for a in cfg.asr_at_ms)}_min{_fmt(cfg.min_duration_ms)}_{asr_name}"
    )
    return Path(out_dir) / f"{tag}.csv"


def live_match(row: dict) -> str:
    """Tekrar kararı canlı kararla aynı mı: same | diff | n/a."""
    if row["live_utt"] is None:
        return "n/a"
    replay = row["decision"] if row["outcome"] == "decision" else None
    live = row["live_decision"]
    if replay is None and live is None:
        return "same"
    return "same" if replay == live else "diff"


def print_report(session: SessionData, cfg: ReplayConfig, strategy: str, rows: list, onsets: dict, residuals: list):
    print(f"\n=== {session.name} | {strategy} | {cfg.label()} | ASR {rows[0]['asr_source'] if rows else '-'}")
    print(
        f"hiza: ofset {session.alignment.offset_samples} örnek ({session.alignment.offset_source}), "
        f"WAV epoğu {session.alignment.epoch_source}; zaman çizelgesi "
        f"{'log (kesin)' if session.timeline.exact else 'tahmin (eski log)'}"
    )
    if residuals:
        print(
            f"saat kontrolü (vad_event log - ses saati): medyan {statistics.median(residuals):.1f} ms, "
            f"min {min(residuals):.1f}, max {max(residuals):.1f}"
        )
    for warning in session_warnings(session.events, residuals):
        print(f"  UYARI: oturum {warning} (evaluate.py bu oturumu işaretler)")
    srcs = ", ".join(f"{k}={v}" for k, v in sorted(cfg.sources.items()) if v != "log")
    if srcs:
        print(f"logda olmayan/değiştirilen ayarlar: {srcs}")
    print(
        f"onset: tekrar {onsets['replay']}, canlı {onsets['live']}, eşleşen {onsets['matched']}, "
        f"en büyük fark {onsets['max_abs_diff_ms']} ms"
    )
    for utt, diff in onsets["live_unmatched"]:
        print(f"  UYARI: canlı utt {utt}: {ONSET_MATCH_MS:.0f} ms içinde tekrar onset'i yok (en yakın {diff} ms)")
    for utt, diff in onsets["replay_unmatched"]:
        print(f"  UYARI: tekrar utt {utt}: {ONSET_MATCH_MS:.0f} ms içinde canlı onset'i yok (en yakın {diff} ms)")
    header = f"{'utt':>4} {'canlı':>5} {'faz':>8} {'tekrar':>18} {'canlı karar':>18} {'voiced':>7} {'canlı v.':>8} {'trunc':>5}  eşleşme"
    print(header)
    for r in rows:
        if r["phase"] == PHASE_LISTEN and live_match(r) == "same":
            continue
        rep = f"{r['decision']}/{r['source']}" if r["outcome"] == "decision" else r["outcome"]
        live = (
            f"{r['live_decision']}/{r['live_source']}"
            if r["live_decision"]
            else ("assistant_finished" if r["live_assistant_finished"] else "-")
        )
        print(
            f"{r['utt']:>4} {str(r['live_utt']):>5} {r['phase']:>8} {rep:>18} {live:>18} "
            f"{str(r['voiced_ms']):>7} {str(r['live_voiced_ms']):>8} {str(r['truncated'])[0]:>5}  {live_match(r)}"
        )
    active = [r for r in rows if r["phase"] != PHASE_LISTEN or live_match(r) == "diff"]
    live_decisions = sum(1 for u in session.live.values() if u["decision"] is not None)
    same = sum(live_match(r) == "same" for r in active)
    comparable = sum(live_match(r) != "n/a" for r in active)
    print(
        f"canlıyla aynı: {same}/{comparable} (canlıdaki karar sayısı {live_decisions}); "
        f"truncated: {sum(r['truncated'] for r in active)}; "
        f"karar: {sum(r['outcome'] == 'decision' for r in active)}"
    )
    for note in session.timeline.notes:
        print(f"  not: {note}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Kayıtlı oturumu karar stratejileriyle çevrimdışı tekrar oynatır.")
    p.add_argument("sessions", nargs="+", help="oturum adı (20261225_171548) ya da .jsonl/.wav yolu")
    p.add_argument("--strategy", nargs="+", default=None, help="strateji(ler); varsayılan: oturumun stratejisi")
    p.add_argument("--window", nargs="+", type=float, default=None, help="uygulanan karar penceresi (ms)")
    p.add_argument("--windows", nargs="+", type=float, default=None, help="değerlendirilen pencereler (ms)")
    p.add_argument("--lead", type=float, default=None, help="BARGE_IN_DECISION_LEAD_MS")
    p.add_argument("--asr-at", nargs="+", type=float, default=None, help="karar ASR anları (ms)")
    p.add_argument("--asr-preroll-ms", type=float, default=None)
    p.add_argument("--min-duration", type=float, default=None, help="BARGE_IN_MIN_DURATION_MS (duration)")
    p.add_argument("--asr", choices=("log", "model", "none"), default="log", help="karar ASR kaynağı")
    p.add_argument("--asr-latency-ms", type=float, default=150.0, help="--asr model için sanal gecikme")
    p.add_argument("--model-dir", type=Path, default=None,
                   help="acoustic/context (Y3/Y5) modeli; varsayılan BARGE_IN_MODEL_DIR")
    p.add_argument("--out", type=Path, default=REPLAY_DIR, help="CSV klasörü")
    p.add_argument("--no-write", action="store_true", help="CSV yazma")
    return p


def make_asr(name: str, session: SessionData, cfg: ReplayConfig, latency_ms: float, model_cache: dict):
    if name == "none":
        return NoAsr()
    if name == "log":
        return LogAsr(session.events)
    model = (session.start.get("asr") or {}).get("partial_model") or SETTINGS.asr_partial_model
    if model not in model_cache:
        model_cache[model] = ModelAsr(latency_ms, cfg.sample_rate, model_size=model)
    return model_cache[model]


def main(argv=None, vad_factory=make_vad, model_asr=None) -> list:
    args = build_parser().parse_args(argv)
    all_rows = []
    model_cache = {} if model_asr is None else {"_": model_asr}
    for arg in args.sessions:
        session = load_session(resolve_stem(arg))
        overrides = {
            "windows_ms": args.windows,
            "lead_ms": args.lead,
            "asr_at_ms": args.asr_at,
            "asr_preroll_ms": args.asr_preroll_ms,
            "min_duration_ms": args.min_duration,
        }
        base = session_config(session.start, overrides)
        strategies = args.strategy or [session.start.get("strategy") or SETTINGS.barge_in_strategy]
        windows = args.window or [None]  # None: oturumun (ya da config'in) penceresi
        trace = run_vad(session.mic, base, vad_factory)  # VAD ayarları pencerelerden bağımsız
        residuals = clock_residuals_ms(session.events, session.alignment)
        for window in windows:
            cfg = session_config(session.start, dict(overrides, decision_window_ms=window))
            for strategy in strategies:
                if model_asr is not None and args.asr == "model":
                    asr = model_asr
                else:
                    asr = make_asr(args.asr, session, cfg, args.asr_latency_ms, model_cache)
                rows = replay_session(session, cfg, strategy, asr, trace=trace, model_dir=args.model_dir)
                onsets = compare_onsets(rows, session.live)
                print_report(session, cfg, strategy, rows, onsets, residuals)
                if not args.no_write:
                    path = output_path(args.out, session.name, strategy, cfg, asr.name, rows[0]["model"] if rows else "")
                    write_csv(rows, cfg.windows_ms, path, redact_text=is_encrypted_stem(session.stem))
                    print(f"CSV: {path}")
                all_rows.extend(rows)
    return all_rows


if __name__ == "__main__":
    main()
