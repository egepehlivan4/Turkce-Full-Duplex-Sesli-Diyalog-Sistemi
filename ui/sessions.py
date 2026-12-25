"""Kayıtlı oturumlar: liste ve çizelge için olaylar (results/sessions/*.jsonl
+ .wav). Yalnızca okur; bozuk satır atlanır ve sayılır."""

import json
import re
from pathlib import Path

from ui.server import ApiError

SESSION_RE = re.compile(r"^[0-9A-Za-z_\-]{1,64}$")
# Çizelge / karar kartı için gereken olaylar (OturumModeli, app.js).
TIMELINE_EVENTS = {"session_start", "state_change", "vad_event", "asr_final", "tts_start", "tts_end", "interrupt",
                   "decision_window", "decision", "session_end", "turn_end", "cue_shown"}


def session_file(sessions_dir: Path, session: str, suffix: str) -> Path:
    if not SESSION_RE.match(session or ""):
        raise ApiError(400, "geçersiz oturum adı")
    return Path(sessions_dir) / f"{session}{suffix}"


def read_events(path: Path) -> tuple:
    """(olaylar, bozuk satır sayısı)."""
    events, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    return events, bad


def summarize(path: Path) -> dict:
    events, bad = read_events(path)
    start = next((e for e in events if e.get("event") == "session_start"), {})
    end = next((e for e in reversed(events) if e.get("event") == "session_end"), {})
    duration = max((e.get("elapsed_s") or 0.0 for e in events), default=0.0)  # çizelge ekseniyle aynı (log başı = 0)
    kind = "yönergeli kayıt" if "prompts" in start or any(e.get("event") == "cue_shown" for e in events) else "diyalog"
    return {
        "id": path.stem,
        "yontem": start.get("strategy"),
        "tur": kind,
        "sure_s": round(max(duration, 0.0), 1),
        "ses": path.with_suffix(".wav").is_file(),
        "kesinti": end.get("interrupts_speak"),
        "karar": sum(1 for e in events if e.get("event") == "decision"),
        "bozuk_satir": bad,
    }


def list_sessions(sessions_dir: Path) -> list:
    out = []
    for path in sorted(Path(sessions_dir).glob("*.jsonl"), reverse=True):
        if SESSION_RE.match(path.stem):
            out.append(summarize(path))
    return out


def timeline(sessions_dir: Path, session: str) -> dict:
    path = session_file(sessions_dir, session, ".jsonl")
    if not path.is_file():
        raise ApiError(404, f"oturum yok: {session}")
    events, bad = read_events(path)
    return {"id": session, "olaylar": [e for e in events if e.get("event") in TIMELINE_EVENTS],
            "ses": path.with_suffix(".wav").is_file(), "bozuk_satir": bad}
