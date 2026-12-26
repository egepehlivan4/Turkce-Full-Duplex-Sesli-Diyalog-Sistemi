"""Arayüz açık / kapalı karar gecikmesi (sahte donanım, gerçek zamanlı
mikrofon temposu: 20 ms'lik chunk 20 ms'de). Controller, VAD durum makinesi
ve strateji gerçek; mikrofon/ASR/LLM/TTS/hoparlör sahte.

Modlar:
  kapali    listener yok (main.py ile aynı)
  acik      EventBus'a yayın + canlı seviye thread'i (ui.levels.LiveLevels), tarayıcı yok
  takili    EventBus + hiç okumayan tarayıcı (kuyruk dolu, olay atılır)
  sse       gerçek UiServer + olayları okuyan HTTP SSE istemcisi

Çalıştırma: cd tests/unit && ../../.venv/bin/python ui_latency_bench.py [tekrar]
"""

import contextlib
import http.client
import io
import json
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _fakes import FakeASR, FakeLLM, FakeSpeaker, FakeTTS, ResourceMonitor, ScriptedMic  # noqa: E402
from modules import controller as controller_mod  # noqa: E402
from modules.controller import SPEAK  # noqa: E402
from modules.strategies import DurationStrategy  # noqa: E402
from modules.vad import VAD  # noqa: E402
from ui.events import EventBus  # noqa: E402
from ui.levels import LiveLevels  # noqa: E402
from ui.server import UiServer  # noqa: E402

MODES = ("kapali", "acik", "takili", "sse")


class ProbVAD(VAD):
    def __init__(self, probabilities):
        super().__init__(threshold=0.5, min_speech_ms=250, min_silence_ms=500)
        self._probs = list(probabilities)

    def _run_model(self, window):
        return self._probs.pop(0) if self._probs else 0.0


class _App:
    get_routes, post_routes = {}, {}

    def clock(self):
        return None

    def audio_path(self, s):
        return None


def _sse_reader(port, token, stop, counter):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", f"/api/olaylar?anahtar={token}", headers={"Host": f"127.0.0.1:{port}"})
    r = conn.getresponse()
    while not stop.is_set():
        line = r.fp.readline()
        if not line:
            break
        if line.startswith(b"data: "):
            counter[0] += 1
    conn.close()


def run_once(mode: str, tmpdir: Path) -> dict:
    probs = [0.02] * 10 + [0.95] * 29 + [0.02] * 30  # ~928 ms konuşma: Y2 (600 ms) W750'de KES
    monitor = ResourceMonitor()
    comps = {"mic": ScriptedMic(0), "vad": ProbVAD(probs), "asr": FakeASR(texts=("birinci", "dur bir saniye")),
             "llm": FakeLLM(monitor, sentences=("Uzun bir cevap cümlesi.",)), "tts": FakeTTS(monitor, audio_s=5.0),
             "speaker": FakeSpeaker(monitor)}
    bus = server = reader = None
    stop = threading.Event()
    counter = [0]
    listener = None
    if mode != "kapali":
        bus = EventBus(maxsize=4 if mode == "takili" else 1000)
        listener = bus.publish
        if mode == "takili":
            bus.subscribe()  # hiç okunmaz
        if mode == "sse":
            server = UiServer(_App(), 0, bus)
            threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
            reader = threading.Thread(target=_sse_reader, args=(server.port, server.token, stop, counter), daemon=True)
            reader.start()
            deadline = time.time() + 2
            while bus.subscriber_count == 0 and time.time() < deadline:
                time.sleep(0.01)
    real = controller_mod.SessionLogger
    with mock.patch.object(controller_mod, "SessionLogger", lambda sid: real(sid, sessions_dir=tmpdir)):
        c = controller_mod.Controller(ui=lambda line: None, components=comps, strategy=DurationStrategy(min_duration_ms=600),
                                      listener=listener)
    c._handle_speech_start()
    c._handle_speech_end()
    deadline = time.time() + 3
    while c.state != SPEAK and time.time() < deadline:
        time.sleep(0.002)
    comps["mic"].n_chunks = -(-len(probs) * 512 // 320)
    levels = None
    seviye = [0]
    if bus:  # arayüz açıkken canlıdaki gibi seviye thread'i de çalışır (ui/live.py)
        def yayin(rec, keep=True):
            seviye[0] += 1
            bus.publish(rec, keep=keep)
        levels = LiveLevels(c.recorder, c.logger.start, yayin)
        levels.start()
    with contextlib.redirect_stdout(io.StringIO()):
        c.run()
    if levels:
        levels.stop()
    records = [json.loads(line) for line in c.logger.path.read_text(encoding="utf-8").splitlines()]
    stop.set()
    if server:
        server.stopping.set()
        server.shutdown()
        server.server_close()
    d = [r for r in records if r["event"] == "decision" and r.get("source") == "window"]
    w = [r for r in records if r["event"] == "decision_window" and r.get("applied")]
    sub_drop = sum(s.dropped for s in list(bus._subs)) if bus else 0
    return {"latency_ms": d[0]["decision_latency_ms"] if d else None,
            "queue_ms": (w[0].get("timing") or {}).get("queue_ms") if w else None,
            "decision": d[0]["decision"] if d else None, "events": len(records), "dropped": sub_drop,
            "sse_read": counter[0], "seviye": seviye[0]}


def bench(repeats: int = 5) -> dict:
    out = {m: [] for m in MODES}
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(repeats):
            for m in MODES:  # sıralı ve iç içe: makine yükü modlara eşit dağılsın
                out[m].append(run_once(m, Path(tmp)))
    return out


def summarize(out: dict) -> str:
    lines = ["| mod | n | karar | gecikme medyan / en çok (ms) | kuyruk medyan (ms) | atılan olay | SSE okunan | seviye olayı |",
             "|---|---|---|---|---|---|---|---|"]
    for m, rows in out.items():
        lat = [r["latency_ms"] for r in rows if r["latency_ms"] is not None]
        q = [r["queue_ms"] for r in rows if r["queue_ms"] is not None]
        lines.append(f"| {m} | {len(rows)} | {','.join(sorted({r['decision'] for r in rows}))} | "
                     f"{statistics.median(lat):.1f} / {max(lat):.1f} | {statistics.median(q):.2f} | "
                     f"{sum(r['dropped'] for r in rows)} | {sum(r['sse_read'] for r in rows)} | {sum(r['seviye'] for r in rows)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    result = bench(n)
    print(summarize(result))
