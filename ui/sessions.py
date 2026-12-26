"""Kayıtlı oturumlar: liste ve çizelge için olaylar (results/sessions/*.jsonl
+ .wav). Yalnızca okur; bozuk satır atlanır ve sayılır.

Deney oturumları (results/deney/<kod>/<kod>-<aşama>-<zaman>.jsonl.enc + .wav.enc)
yalnızca kasa açıkken (app.py --deney, parola girilmiş) listelenir ve bellekte
açılır; diske açık hâli yazılmaz."""

import json
import re
from pathlib import Path

from ui.server import ApiError

SESSION_RE = re.compile(r"^[0-9A-Za-z_\-]{1,64}$")
PARTICIPANT_RE = re.compile(r"^([KE]\d{2,3})-")
# Çizelge / karar kartı için gereken olaylar (OturumModeli, app.js).
TIMELINE_EVENTS = {"session_start", "state_change", "vad_event", "asr_final", "tts_start", "tts_end", "interrupt",
                   "decision_window", "decision", "session_end", "turn_end", "cue_shown", "deney_kart"}


class Source:
    """Oturumların bulunduğu yerler: açık klasör + (kasa açıksa) deney klasörü."""

    def __init__(self, sessions_dir: Path, experiment_dir: Path | None = None, vault=None):
        self.sessions_dir = Path(sessions_dir)
        self.experiment_dir = Path(experiment_dir) if experiment_dir else None
        self.vault = vault

    def paths(self, session: str) -> tuple:
        """(jsonl yolu, wav yolu, şifreli_mi). Bulunamazsa ApiError 404."""
        if not SESSION_RE.match(session or ""):
            raise ApiError(400, "geçersiz oturum adı")
        m = PARTICIPANT_RE.match(session)
        if m:
            if self.vault is None or self.experiment_dir is None:
                raise ApiError(404, f"oturum yok: {session}")
            d = self.experiment_dir / m.group(1)
            return d / f"{session}.jsonl.enc", d / f"{session}.wav.enc", True
        return self.sessions_dir / f"{session}.jsonl", self.sessions_dir / f"{session}.wav", False

    def read_events(self, path: Path, encrypted: bool) -> tuple:
        if encrypted:
            events, bad, _cut = self.vault.read_jsonl(path)
            return events, bad
        return read_events(path)

    def wav_bytes(self, session: str) -> bytes | None:
        _, wav, encrypted = self.paths(session)
        if not wav.is_file():
            return None
        return self.vault.read_bytes(wav)[0] if encrypted else wav.read_bytes()

    def list(self) -> list:
        out = []
        for path in sorted(self.sessions_dir.glob("*.jsonl"), reverse=True):
            if SESSION_RE.match(path.stem):
                out.append(summarize(path, path.with_suffix(".wav"), read_events(path)))
        if self.vault is not None and self.experiment_dir and self.experiment_dir.is_dir():
            enc = sorted(self.experiment_dir.glob("*/*.jsonl.enc"), key=lambda p: p.name.split("-")[-1], reverse=True)
            for path in enc:
                sid = path.name[: -len(".jsonl.enc")]
                if PARTICIPANT_RE.match(sid):
                    out.append(summarize(path, path.with_name(f"{sid}.wav.enc"), self.read_events(path, True), sid))
        return out

    def timeline(self, session: str) -> dict:
        path, wav, encrypted = self.paths(session)
        if not path.is_file():
            raise ApiError(404, f"oturum yok: {session}")
        events, bad = self.read_events(path, encrypted)
        return {"id": session, "olaylar": [e for e in events if e.get("event") in TIMELINE_EVENTS],
                "ses": wav.is_file(), "bozuk_satir": bad}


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


def summarize(path: Path, wav: Path | None = None, read: tuple | None = None, sid: str | None = None) -> dict:
    events, bad = read if read is not None else read_events(path)
    wav = wav if wav is not None else path.with_suffix(".wav")
    start = next((e for e in events if e.get("event") == "session_start"), {})
    end = next((e for e in reversed(events) if e.get("event") == "session_end"), {})
    duration = max((e.get("elapsed_s") or 0.0 for e in events), default=0.0)  # çizelge ekseniyle aynı (log başı = 0)
    if start.get("deney_asama"):
        kind = "deney"
    elif "prompts" in start or any(e.get("event") == "cue_shown" for e in events):
        kind = "yönergeli kayıt"
    else:
        kind = "diyalog"
    out = {
        "id": sid or path.stem,
        "yontem": start.get("strategy"),
        "tur": kind,
        "sure_s": round(max(duration, 0.0), 1),
        "ses": wav.is_file(),
        "kesinti": end.get("interrupts_speak"),
        "karar": sum(1 for e in events if e.get("event") == "decision"),
        "bozuk_satir": bad,
    }
    if kind == "deney":
        out["deney"] = {"kod": start.get("deney_kod"), "asama": start.get("deney_asama"),
                        "mod": start.get("deney_mod"), "bitti": bool(end)}
    return out


def list_sessions(sessions_dir: Path) -> list:
    return Source(sessions_dir).list()


def timeline(sessions_dir: Path, session: str) -> dict:
    return Source(sessions_dir).timeline(session)
