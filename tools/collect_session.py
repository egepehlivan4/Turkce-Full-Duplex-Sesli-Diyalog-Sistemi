"""
Yönergeli kayıt: asistan (LLM YOK) data/prompts/ altındaki hazır klinik
metinleri TTS ile kesintisiz okur; konuşma sürerken rastgele anlarda ekranda
büyük bir yönerge çıkar ve kullanıcı ne yapacağını görür (NE söyleyeceği
yazılmaz):

    GERİ BİLDİRİM VER      -> backchannel
    SÖZÜ KES               -> interruption
    SORUYU CEVAPLA         -> interruption (yalnızca soru cümlesinin hemen
                              ardından, asistan devam ederken)
    ÖKSÜR ya da SES ÇIKAR  -> other

SÖZÜ KES ve GERİ BİLDİRİM VER hem bilgi hem soru cümlelerinde ve soru
cümlesinden SONRA da çıkar (bağlam tek başına cevabı ele vermesin). Tepkinin
cümle içindeki yeri (erken / orta / geç dilim) dört türde eşit planlanır:
yönerge, tepki ~REACTION_S sonra hedef dilime düşecek anda gösterilir.
Oturum sonunda GERÇEKLEŞEN yer tür x dilim tablosuyla yazılır ve logda
(cue_position_table) durur; dengesizse uyarı verilir. Asistan HİÇ susmaz (strateji "never"),
böylece örnekler truncated olmaz.

Bağlama: yönergeden sonraki 3 sn içindeki ilk ses (VAD onset'i) o yönergenin
örneğidir. Ses çıkmayan (no_response) ve yönerge anında kullanıcı zaten
konuşuyorken (overlap) yönergeler ayrı sayılır. "x" + Enter son örneği
geçersiz sayar, "q" + Enter kaydı bitirir.

Çıktı (replay ile çalışır): results/sessions/<oturum>.jsonl + .wav (mevcut
SessionLogger/SessionRecorder; DecisionEngine ses/duvar saati için), ve
etiketler results/labels/<oturum>_yonerge.csv (yönerge türü ayrıca).

Çalıştırma (kulaklık takılı):
    python tools/collect_session.py --seed 1
    python tools/collect_session.py --seed 2 --cues 32
"""

import argparse
import csv
import math
import random
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SETTINGS
from modules.context import PHASE_SPEAK, assistant_phase_at, is_question
from modules.controller import SessionLogger, SessionRecorder, log_session_start, wait_sound_start
from modules.decision import DecisionEngine

PROMPTS_PATH = SETTINGS.base_dir / "data" / "prompts" / "klinik_metinler.txt"
LABELS_DIR = SETTINGS.base_dir / "results" / "labels"
LABELER = "yonerge"

CUE_TEXT = {
    "backchannel": "GERİ BİLDİRİM VER",
    "interrupt": "SÖZÜ KES",
    "answer": "SORUYU CEVAPLA",
    "other": "ÖKSÜR ya da SES ÇIKAR",
}
CUE_LABEL = {"backchannel": "backchannel", "interrupt": "interruption", "answer": "interruption", "other": "other"}
CUE_KINDS = ("backchannel", "interrupt", "answer", "other")  # türler eşit sayıda (artan baştakilere)

DEFAULT_CUES = 24  # dilim kuralıyla 100 seedde plan medyanı 6,5 dk (4,2-10,7; test süreleri 0,07 sn/karakter)
RESPONSE_WINDOW_S = 3.0  # yönergeden sonra bu sürede başlayan ilk ses bağlanır
RESOLVE_GRACE_S = 0.5  # SPEECH_START, onset'ten ~min_speech_ms sonra gelir
MIN_GAP_S = 6.0  # iki yönerge arası (> 3 sn pencere: pencereler çakışmaz)
TAIL_S = 3.5  # yönergeden sonra asistan AYNI metinde (turda) en az bu kadar daha konuşur.
# Cümleler arası kısa boşluklar sayılır (mevcut SPEAK kuralı: aynı turun iki cümlesi arası
# SPEAK); metinler arası PASSAGE_PAUSE_S boşluğu SAYILMAZ (tur biter, faz LISTEN olur:
# tepki oraya düşerse örnek kullanılamaz; 20261225_215525'te 3 örnek böyle kaybedildi).
PASSAGE_PAUSE_S = 0.6  # iki metin arası
SENTENCE_PAUSE_S = 0.05  # planlama tahmini (cümleler arka arkaya çalar)


# --- metinler ve plan ------------------------------------------------------


def load_passages(path: Path) -> list:
    """Boş satırla ayrılmış paragraflar; her satır bir cümle; # yorum."""
    passages, current = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("#"):
            continue
        if not line:
            if current:
                passages.append(current)
            current = []
            continue
        current.append(line)
    if current:
        passages.append(current)
    return passages


def split_quotas(n_cues: int) -> dict:
    """Türler dengeli: her türe n // 4, kalan CUE_KINDS sırasıyla birer."""
    base, extra = divmod(n_cues, len(CUE_KINDS))
    return {kind: base + (i < extra) for i, kind in enumerate(CUE_KINDS)}


# Tepkinin cümle içindeki yeri (cümle süresinin oranı). Dört yönerge türünde de
# dilimler eşit planlanır: 20261225_215525'te geri bildirimler hep cümle başına
# (önceki cümleden taşarak), SORUYU CEVAPLA hep ilerisine düştü ve model "cümlenin
# ilerisi = sus" kestirmesini öğrendi. Plan hedefi dilimin ortası; gerçekleşen yer
# oturum sonunda ölçülür (position_table).
SLICES = {"erken": (0.10, 0.30), "orta": (0.40, 0.60), "gec": (0.70, 0.90)}
SLICE_EDGES = (1 / 3, 2 / 3)  # gerçekleşen yerin dilimi: [0, 1/3) erken, [1/3, 2/3) orta, [2/3, 1] geç
REACTION_S = 1.5  # yönergeden sese beklenen süre (20261225_215525 bağlanan 35 örneğin medyanı 1,50 sn)
ANSWER_LEAD_S = 1.0  # SORUYU CEVAPLA soru cümlesinin son ~1 sn'sinden önce çıkmaz (erken dilim için gerekli)
MIN_SHOW_S = 0.3  # yönerge, metnin (turun) sesi başladıktan en az bu kadar sonra çıkar


@dataclass(frozen=True)
class PlannedCue:
    cue_id: int
    position: int  # plan.order içindeki sıra
    sentence: int  # yönergenin GÖSTERİLDİĞİ cümle
    offset_s: float  # gösterildiği cümlenin ses başlangıcından itibaren
    kind: str
    sentence_text: str  # tepkinin düşmesi planlanan (hedef) cümle
    sentence_is_question: bool  # hedef cümle soru mu
    target_sentence: int = -1
    target_slice: str = ""
    prev_is_question: bool = False  # hedef cümleden önceki cümle soru mu


@dataclass
class Plan:
    order: list  # okunacak paragrafların indeksleri (tekrar edebilir)
    cues: list
    est_duration_s: float
    unfilled: dict  # yerleştirilemeyen yönergeler (tür -> sayı)

    def cue_at(self, position: int, sentence: int):
        return next((c for c in self.cues if c.position == position and c.sentence == sentence), None)


def split_slices(n: int) -> dict:
    """Bir türün n yönergesi dilimlere eşit (kalan SLICES sırasıyla)."""
    base, extra = divmod(n, len(SLICES))
    return {name: base + (i < extra) for i, name in enumerate(SLICES)}


def plan_session(
    passages: list,
    durations: dict,
    n_cues: int,
    seed: int,
    min_gap_s: float = MIN_GAP_S,
    tail_s: float = TAIL_S,
    cue_prob: float = 0.9,
    max_rounds: int = 3,
    reaction_s: float = REACTION_S,
) -> Plan:
    """Yönergeleri planlar (seed ile tekrarlanabilir). durations: (paragraf,
    cümle) -> sn. Her yönergenin bir HEDEF cümlesi ve dilimi (erken/orta/geç)
    vardır; yönerge, tepki (reaction_s sonra) o dilimin içine düşecek anda
    gösterilir (gerekirse önceki cümlede). Kurallar: türler ve her türde
    dilimler eşit; iki yönerge arası >= min_gap_s; yönergeden sonra asistan
    AYNI metinde en az tail_s daha konuşur; SORUYU CEVAPLA yalnızca hedef cümle
    bir soru cümlesinin ardındaysa ve soru bitmeden en çok ANSWER_LEAD_S önce;
    GERİ BİLDİRİM / SÖZÜ KES / SES hem bilgi hem soru cümlelerinde, ayrıca soru
    cümlesinden SONRA da (bağlam cevabı ele vermesin)."""
    rng = random.Random(seed)
    quotas = split_quotas(n_cues)
    slices = {k: split_slices(n) for k, n in quotas.items()}
    # Bağlam cevabı ele vermesin. İhtiyaçlar (tür -> bağlam -> en az sayı):
    # geri bildirim / söz kesme hem soru hem bilgi cümlesinde; bunlar ve ses
    # çıkarma en az üçte bir soru cümlesinden SONRAKİ cümlede (SORUYU CEVAPLA hep orada).
    needs = {}
    for k, n in quotas.items():
        needs[k] = {} if k == "answer" else {("prev", True): math.ceil(n / 3)}
        if k in ("backchannel", "interrupt"):
            needs[k].update({("cur", True): 1, ("cur", False): 1})

    def left_needs(kind, ctx):
        return sum(max(0, v - (1 if c in ctx else 0)) for c, v in needs[kind].items())

    def allowed(kind, ctx):  # yerleştirince kalan kota kalan ihtiyaçları karşılayabilmeli
        return quotas[kind] - 1 >= left_needs(kind, ctx)

    def context_bonus(kind, ctx):
        return 4.0 ** sum(1 for c, v in needs[kind].items() if v > 0 and c in ctx)

    order, cues = [], []
    t, last = 0.0, float("-inf")
    used = set()  # (position, gösterilen cümle): bir cümlede tek yönerge

    for _ in range(max_rounds):
        indices = list(range(len(passages)))
        rng.shuffle(indices)
        for p in indices:
            if sum(quotas.values()) == 0 and t - last >= tail_s:
                break  # yönergeler bitti ve son yönergeden sonra asistan yeterince konuştu
            order.append(p)
            position = len(order) - 1
            sentences = passages[p]
            ds = [durations[(p, j)] for j in range(len(sentences))]
            starts = [t + sum(ds[:j]) + SENTENCE_PAUSE_S * j for j in range(len(sentences))]
            end_of_passage = starts[-1] + ds[-1]
            for j, text in enumerate(sentences):
                if sum(quotas.values()) == 0 or rng.random() >= cue_prob:
                    continue
                cur_q = is_question(text)
                prev_q = j > 0 and is_question(sentences[j - 1])
                ctx = {("cur", cur_q), ("prev", prev_q)}
                kinds = [k for k in CUE_KINDS if quotas[k] > 0 and (k != "answer" or prev_q) and allowed(k, ctx)]
                rng.shuffle(kinds)
                kinds.sort(key=lambda k: -quotas[k] * context_bonus(k, ctx) * (1.5 if k == "answer" else 1.0))
                chosen = None
                for kind in kinds:
                    options = []
                    for name, (lo, hi) in SLICES.items():
                        if slices[kind][name] <= 0:
                            continue
                        # Gösterim anı sınırları -> hedef tepki anı (r, cümle başından) aralığı
                        earliest = max(starts[0] + MIN_SHOW_S, last + min_gap_s)
                        if kind == "answer":
                            earliest = max(earliest, starts[j] - ANSWER_LEAD_S)  # soru sorulmadan "cevapla" denmez
                        latest = end_of_passage - tail_s
                        r_lo = max(lo * ds[j], earliest - starts[j] + reaction_s)
                        r_hi = min(hi * ds[j], latest - starts[j] + reaction_s)
                        if r_lo > r_hi:
                            continue
                        show = starts[j] + rng.uniform(r_lo, r_hi) - reaction_s
                        k = max(i for i in range(len(starts)) if starts[i] <= show)
                        if (position, k) in used:
                            continue
                        options.append((slices[kind][name], rng.random(), name, show, k))
                    if options:
                        _, _, name, show, k = max(options)
                        chosen = (kind, name, show, k)
                        break
                if chosen is None:
                    continue
                kind, name, show, k = chosen
                offset = min(show - starts[k], ds[k])
                cues.append(PlannedCue(len(cues) + 1, position, k, round(offset, 3), kind, text, cur_q, j, name, prev_q))
                quotas[kind] -= 1
                slices[kind][name] -= 1
                for c in (("cur", cur_q), ("prev", prev_q)):
                    if needs[kind].get(c, 0) > 0:
                        needs[kind][c] -= 1
                used.add((position, k))
                last = show
            t = end_of_passage + SENTENCE_PAUSE_S + PASSAGE_PAUSE_S
        if sum(quotas.values()) == 0:
            break
    return Plan(order, cues, round(t, 1), {k: v for k, v in quotas.items() if v})


def sentence_position(segments: list, t: float) -> tuple:
    """t anında çalan cümlede geçen oran ve ms (cümle dışı: (None, None))."""
    for seg in segments:
        dur = (seg.get("duration_ms") or 0.0) / 1000.0
        if seg["start_s"] <= t < seg["start_s"] + dur:
            return (t - seg["start_s"]) / dur, round((t - seg["start_s"]) * 1000.0, 1)
    return None, None


def realized_slice(frac) -> str:
    if frac is None or not 0.0 <= frac <= 1.0:
        return "cumle_disi"
    return "erken" if frac < SLICE_EDGES[0] else "orta" if frac < SLICE_EDGES[1] else "gec"


def position_table(samples: list, max_share_gap: float = 0.34, max_median_gap_ms: float = 800.0) -> tuple:
    """Gerçekleşen tepki yeri: samples [{"cue_type", "frac", "ms"}] (frac: sesin
    başladığı anda cümlenin geçen oranı; ms: cümle başından ms; cümle dışı None).
    Dönüş (satırlar, uyarılar). Uyarı: iki türde (n >= 3) bir dilimin payı
    max_share_gap'ten fazla farklı ya da cümle başından medyan ms farkı
    max_median_gap_ms'ten büyük (model konumu türün yerine öğrenebilir)."""
    import statistics

    names = ("erken", "orta", "gec", "cumle_disi")
    rows = []
    for kind in CUE_KINDS:
        mine = [s for s in samples if s["cue_type"] == kind]
        c = Counter(realized_slice(s.get("frac")) for s in mine)
        ms = [s["ms"] for s in mine if s.get("ms") is not None]
        rows.append({"tur": kind, "n": len(mine), **{n: c[n] for n in names},
                     "medyan_ms": round(statistics.median(ms)) if ms else None})
    warnings = []
    big = [r for r in rows if r["n"] >= 3]
    for a, b in ((a, b) for i, a in enumerate(big) for b in big[i + 1 :]):
        for n in ("erken", "orta", "gec"):
            gap = abs(a[n] / a["n"] - b[n] / b["n"])
            if gap > max_share_gap:
                warnings.append(f"{n} dilimi dengesiz: {a['tur']} %{a[n] / a['n'] * 100:.0f}, "
                                f"{b['tur']} %{b[n] / b['n'] * 100:.0f}")
        if a["medyan_ms"] is not None and b["medyan_ms"] is not None and abs(a["medyan_ms"] - b["medyan_ms"]) > max_median_gap_ms:
            warnings.append(f"cümle başından medyan farkı: {a['tur']} {a['medyan_ms']} ms, {b['tur']} {b['medyan_ms']} ms")
    small = [r["tur"] for r in rows if 0 < r["n"] < 3]
    if small:
        warnings.append(f"az örnek (< 3), dengeye bakılamadı: {', '.join(small)}")
    return rows, warnings


def format_position_table(rows: list, warnings: list) -> str:
    lines = ["Tepki yeri (GERÇEKLEŞEN; cümle süresinin oranı):",
             f"{'tür':<12}{'n':>3}{'erken':>7}{'orta':>6}{'geç':>5}{'dışı':>6}{'medyan ms':>11}"]
    for r in rows:
        lines.append(f"{r['tur']:<12}{r['n']:>3}{r['erken']:>7}{r['orta']:>6}{r['gec']:>5}{r['cumle_disi']:>6}"
                     f"{r['medyan_ms'] if r['medyan_ms'] is not None else '-':>11}")
    lines += [f"UYARI: {w}" for w in warnings] or ["dilimler türler arasında dengeli"]
    return "\n".join(lines)


# --- yönerge bağlama -------------------------------------------------------


def resolve_cue(shown_s: float, utterances: list, window_s: float = RESPONSE_WINDOW_S):
    """Yönerge sonucu: ("overlap", None) yönerge anında süren bir konuşma
    varsa; ("bound", utt) [shown, shown+window] içinde başlayan ilk konuşma;
    yoksa ("no_response", None). utterances: [{"utt", "onset_s", "end_s"}]."""
    for u in utterances:
        if u["onset_s"] < shown_s and (u["end_s"] is None or u["end_s"] > shown_s):
            return "overlap", None
    for u in sorted(utterances, key=lambda u: u["onset_s"]):
        if shown_s <= u["onset_s"] <= shown_s + window_s:
            return "bound", u
    return "no_response", None


def banner(text: str) -> str:
    """Terminalde büyük yönerge (yalnızca ASCII çerçeve; her konsolda çalışır)."""
    spaced = "  ".join(text)
    width = len(spaced) + 12
    edge = "#" * width
    empty = "#" + " " * (width - 2) + "#"
    return "\n" * 4 + "\n".join([edge, empty, empty, "#     " + spaced + "     #", empty, empty, edge]) + "\n"


LABEL_FIELDS = ["session", "utt", "onset_ms", "label", "labeler", "cue_id", "cue_type"]


def write_labels(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LABEL_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


# --- kayıt -----------------------------------------------------------------


class Collector:
    """Asistan metinleri çalar (playback thread), ana thread mikrofonu
    okur (VAD, DecisionEngine, kayıt) ve yönergeleri bağlar."""

    def __init__(
        self,
        passages: list,
        plan: Plan,
        audio: dict,
        mic,
        vad,
        speaker,
        logger: SessionLogger,
        recorder: SessionRecorder,
        labels_dir: Path = LABELS_DIR,
        display=print,
        window_s: float = RESPONSE_WINDOW_S,
        grace_s: float = RESOLVE_GRACE_S,
        passage_pause_s: float = PASSAGE_PAUSE_S,
        session_extra: dict | None = None,
        read_commands: bool = True,
    ):
        self.passages, self.plan, self.audio = passages, plan, audio
        self.mic, self.vad, self.speaker = mic, vad, speaker
        self.logger, self.recorder = logger, recorder
        self.display = display
        self.window_s, self.grace_s, self.passage_pause_s = window_s, grace_s, passage_pause_s
        self.session_extra = session_extra or {}
        self.read_commands = read_commands
        self.session = logger.path.stem
        self.labels_path = Path(labels_dir) / f"{self.session}_{LABELER}.csv"
        self.engine = DecisionEngine(mic.sample_rate, vad_threshold=getattr(vad, "threshold", SETTINGS.vad_threshold))

        self._lock = threading.Lock()
        self._turns, self._segments = [], []
        self._pending = []  # [(PlannedCue, shown_s)]
        self._timers = []
        self._utterances = []  # [{"utt", "onset_s", "onset_ms", "end_s"}]
        self._samples = []  # bağlanan örnekler (etiket satırları + durum)
        self.results = Counter()
        self._utt = 0
        self._started = False
        self._playback_done = threading.Event()
        self._stop = threading.Event()
        self._invalidate_requests = 0

    # playback thread ------------------------------------------------------

    def _show_cue(self, cue: PlannedCue) -> None:
        if self._stop.is_set():
            return
        shown = time.perf_counter()
        with self._lock:
            self._pending.append((cue, shown))
        self.display(banner(CUE_TEXT[cue.kind]))
        self.logger.log(
            "cue_shown",
            cue_id=cue.cue_id,
            cue_type=cue.kind,
            label=CUE_LABEL[cue.kind],
            text=CUE_TEXT[cue.kind],
            shown_s=self.logger.elapsed(shown),
            sentence=cue.sentence_text,
            sentence_is_question=cue.sentence_is_question,
        )

    def _playback(self) -> None:
        try:
            for position, p in enumerate(self.plan.order):
                if self._stop.is_set():
                    break
                turn = {"id": position + 1, "start_s": time.perf_counter(), "end_s": None}
                with self._lock:
                    self._turns.append(turn)
                played = 0
                for j, text in enumerate(self.passages[p]):
                    if self._stop.is_set():
                        break
                    audio, sr = self.audio[(p, j)]
                    play_call = time.perf_counter()
                    self.speaker.play(audio, sr)
                    actual = wait_sound_start(self.speaker, play_call, self.logger)
                    self.recorder.add_speaker_audio(actual, audio, sr)
                    segment = {
                        "turn": turn["id"],
                        "text": text,
                        "start_s": actual,
                        "duration_ms": len(audio) / sr * 1000.0,
                        "end_s": None,
                        "completed": False,
                    }
                    with self._lock:
                        self._segments.append(segment)
                    self.logger.log(
                        "tts_start",
                        text=text,
                        utt=turn["id"],
                        sound_start_s=self.logger.elapsed(actual),
                        duration_ms=segment["duration_ms"],
                    )
                    cue = self.plan.cue_at(position, j)
                    if cue is not None:
                        timer = threading.Timer(max(0.0, actual + cue.offset_s - time.perf_counter()), self._show_cue, (cue,))
                        timer.daemon = True
                        self._timers.append(timer)
                        timer.start()
                    self.speaker.wait()
                    _, played_ms = self.speaker.playback_position()
                    with self._lock:
                        segment["end_s"] = actual + played_ms / 1000.0
                        segment["completed"] = not self._stop.is_set()
                    self.logger.log("tts_end", text=text, played_ms=played_ms, completed=segment["completed"])
                    played += 1
                with self._lock:
                    turn["end_s"] = time.perf_counter()
                self.logger.log("turn_end", interrupted=False, played=played, reason="completed")
                self.logger.log(
                    "turn_timeline",
                    utt=turn["id"],
                    start_s=self.logger.elapsed(turn["start_s"]),
                    end_s=self.logger.elapsed(turn["end_s"]),
                )
                self._stop.wait(self.passage_pause_s)
        finally:
            self._playback_done.set()

    # ana thread -----------------------------------------------------------

    def _commands(self) -> None:
        for line in sys.stdin:
            key = line.strip().lower()
            if key == "x":
                with self._lock:
                    self._invalidate_requests += 1
            elif key == "q":
                self._stop.set()
                return

    def _handle_invalidate(self) -> None:
        with self._lock:
            n, self._invalidate_requests = self._invalidate_requests, 0
        for _ in range(n):
            valid = [s for s in self._samples if not s["invalid"]]
            if not valid:
                self.display("(geçersiz sayılacak örnek yok)")
                continue
            sample = valid[-1]
            sample["invalid"] = True
            self.results["invalidated"] += 1
            self.logger.log("cue_invalidated", cue_id=sample["cue_id"], utt=sample["utt"])
            self.display(f"(son örnek geçersiz sayıldı: yönerge {sample['cue_id']})")
            self._write_labels()

    def _write_labels(self) -> None:
        rows = [{k: s[k] for k in LABEL_FIELDS} for s in self._samples if not s["invalid"]]
        write_labels(self.labels_path, rows)

    def _resolve_due(self, now: float, force: bool = False) -> None:
        with self._lock:
            due = [(c, t) for c, t in self._pending if force or now > t + self.window_s + self.grace_s]
            self._pending = [(c, t) for c, t in self._pending if (c, t) not in due]
            turns = [dict(t) for t in self._turns]
            segments = [dict(s) for s in self._segments]
        for cue, shown in due:
            status, utt = resolve_cue(shown, self._utterances, self.window_s)
            if status == "bound" and assistant_phase_at(turns, segments, utt["onset_s"]) != PHASE_SPEAK:
                status = "not_speaking"  # asistan o an çalmıyordu: SPEAK örneği değil
            if status == "bound" and any(s["utt"] == utt["utt"] for s in self._samples):
                status = "overlap"  # aynı ses iki yönergeye bağlanamaz
            self.results[status] += 1
            fields = {"cue_id": cue.cue_id, "cue_type": cue.kind, "label": CUE_LABEL[cue.kind], "status": status}
            if status == "bound":
                frac, ms = sentence_position(segments, utt["onset_s"])
                fields.update(
                    utt=utt["utt"], onset_ms=utt["onset_ms"], response_ms=round((utt["onset_s"] - shown) * 1000.0, 1),
                    target_slice=cue.target_slice, realized_slice=realized_slice(frac),
                    sentence_frac=None if frac is None else round(frac, 3), ms_since_sentence_start=ms,
                )
                self._samples.append(
                    {
                        "session": self.session,
                        "utt": utt["utt"],
                        "onset_ms": utt["onset_ms"],
                        "label": CUE_LABEL[cue.kind],
                        "labeler": LABELER,
                        "cue_id": cue.cue_id,
                        "cue_type": cue.kind,
                        "invalid": False,
                        "frac": frac,
                        "ms": ms,
                    }
                )
                self._write_labels()
            self.logger.log("cue_resolved", **fields)
            self.display(f"[{cue.cue_id}/{len(self.plan.cues)}] {status}")

    def _on_vad_event(self, event, arrival_s: float) -> None:
        if event.kind == "SPEECH_START":
            self._utt += 1
            self.logger.log(
                "vad_event", kind=event.kind, audio_ms=event.timestamp_ms, utt=self._utt, onset_ms=event.onset_ms
            )
            onset_s = self.engine.audio_to_wall(event.onset_ms)
            onset_s = onset_s if onset_s is not None else arrival_s
            self._utterances.append({"utt": self._utt, "onset_s": onset_s, "onset_ms": event.onset_ms, "end_s": None})
            with self._lock:
                turns = [dict(t) for t in self._turns]
                segments = [dict(s) for s in self._segments]
            phase = assistant_phase_at(turns, segments, onset_s)
            if phase == PHASE_SPEAK:
                # Kayıt stratejisi "never": asistan hiç susmaz.
                self.logger.log("decision", utt=self._utt, decision="IGNORE", source="never", phase=phase)
        else:
            self.logger.log("vad_event", kind=event.kind, audio_ms=event.timestamp_ms, utt=self._utt)
            if self._utterances and self._utterances[-1]["end_s"] is None:
                end_s = self.engine.audio_to_wall(event.timestamp_ms)
                self._utterances[-1]["end_s"] = end_s if end_s is not None else arrival_s
            self.logger.log("speech_end", utt=self._utt)

    def run(self) -> Counter:
        self.mic.start()
        player = threading.Thread(target=self._playback, daemon=True)
        if self.read_commands:
            threading.Thread(target=self._commands, daemon=True).start()
        try:
            while True:
                chunk = self.mic.read_chunk(timeout=0.1)
                now = time.perf_counter()
                if chunk is not None:
                    arrival = getattr(self.mic, "last_chunk_time", None) or now
                    self.recorder.add_mic_chunk(chunk, self.mic.sample_rate)
                    if not self._started:
                        self._started = True
                        log_session_start(
                            self.logger, self.recorder, "never", self.mic, self.speaker, self.vad, len(chunk),
                            mode="collect", n_cues=len(self.plan.cues), **self.session_extra,
                        )
                        player.start()  # asistan, mikrofon kaydı başladıktan sonra konuşur
                    self.engine.push_audio(chunk, arrival)
                    self.vad.feed(chunk)
                    for end_ms, prob in self.vad.window_probs:
                        self.engine.push_vad(end_ms, prob)
                    for event in self.vad.events:
                        self._on_vad_event(event, arrival)
                self._handle_invalidate()
                self._resolve_due(now)
                if self._started and self._playback_done.is_set():
                    with self._lock:
                        waiting = bool(self._pending)
                    if not waiting:
                        break
                if self._stop.is_set() and not player.is_alive():
                    break
        except KeyboardInterrupt:
            self._stop.set()
        finally:
            self._shutdown(player)
        return self.results

    def _shutdown(self, player: threading.Thread) -> None:
        self._stop.set()
        for timer in self._timers:
            timer.cancel()
        try:
            self.speaker.stop()
        except Exception as exc:
            print(f"SpeakerOut durdurulamadı: {exc}", file=sys.stderr)
        if player.is_alive():
            player.join(timeout=2.0)
        self._resolve_due(time.perf_counter(), force=True)
        for closer in (self.speaker.close, self.mic.stop):
            try:
                closer()
            except Exception as exc:
                print(f"Kapatılırken hata: {exc}", file=sys.stderr)
        wav_path = self.logger.dir / f"{self.session}.wav"
        try:
            self.recorder.save(wav_path)
        except Exception as exc:
            print(f"Oturum ses kaydı yazılamadı: {exc}", file=sys.stderr)
        self._write_labels()
        by_kind = Counter(s["cue_type"] for s in self._samples if not s["invalid"])
        rows, warnings = position_table([s for s in self._samples if not s["invalid"]])
        self.logger.log("cue_position_table", rows=rows, warnings=warnings)
        self.logger.log("session_end", mode="collect", cue_results=dict(self.results), samples_by_cue=dict(by_kind))
        self.logger.close()
        self.display(
            f"\nKayıt bitti: {self.logger.path.name} + .wav; etiketler {self.labels_path}\n"
            f"yönerge sonuçları: {dict(sorted(self.results.items()))}; örnek: {dict(sorted(by_kind.items()))}\n"
            + format_position_table(rows, warnings)
        )


def synthesize_all(passages: list, tts) -> tuple:
    """Her cümlenin sesi ve süresi (planlama süreleri gerçek TTS sesinden)."""
    audio, durations = {}, {}
    for p, sentences in enumerate(passages):
        for j, text in enumerate(sentences):
            samples, sr = tts.synthesize(text)
            audio[(p, j)] = (samples, sr)
            durations[(p, j)] = len(samples) / sr
    return audio, durations


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Yönergeli kayıt (kulaklıkla).")
    ap.add_argument("--seed", type=int, default=0, help="yönerge planı ve metin sırası (tekrarlanabilir)")
    ap.add_argument("--cues", type=int, default=DEFAULT_CUES,
                    help=f"yönerge sayısı (varsayılan {DEFAULT_CUES}: gerçek TTS süreleriyle ~5-6 dk; türler eşit)")
    ap.add_argument("--prompts", type=Path, default=PROMPTS_PATH)
    args = ap.parse_args(argv)

    from modules.audio_io import MicStream, SpeakerOut
    from modules.tts import TTS
    from modules.vad import VAD

    passages = load_passages(args.prompts)
    print(f"{len(passages)} metin yüklendi; sesler hazırlanıyor...")
    audio, durations = synthesize_all(passages, TTS())
    plan = plan_session(passages, durations, args.cues, args.seed)
    print(
        f"plan: {len(plan.cues)} yönerge, {len(plan.order)} metin, tahmini süre {plan.est_duration_s / 60:.1f} dk"
        + (f"; yerleşmeyen: {plan.unfilled}" if plan.unfilled else "")
    )
    print(f"yönergeler: {dict(Counter(c.kind for c in plan.cues))}")
    print(f"planlanan dilimler: {dict(sorted(Counter((c.kind, c.target_slice) for c in plan.cues).items()))}")
    print("Yönerge çıkınca 3 sn içinde yapın. 'x' + Enter: son örnek geçersiz; 'q' + Enter: bitir.")
    input("Kulaklık takılıysa Enter'a basın...")
    session_id = time.strftime("%Y%m%d_%H%M%S")
    collector = Collector(
        passages,
        plan,
        audio,
        MicStream(),
        VAD(),
        SpeakerOut(),
        SessionLogger(session_id),
        SessionRecorder(),
        session_extra={"seed": args.seed, "prompts": args.prompts.name},
    )
    collector.run()


if __name__ == "__main__":
    main()
