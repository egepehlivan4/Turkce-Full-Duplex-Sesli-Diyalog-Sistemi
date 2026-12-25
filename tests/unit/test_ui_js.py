"""app.js OturumModeli (olay -> çizelge) Node ile, gerçek oturum loguyla.
Node yoksa atlanır (proje bağımlılığı değil; yalnızca doğrulama)."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP_JS = ROOT / "ui" / "static" / "app.js"
SESSION = ROOT / "results" / "sessions" / "20261225_225220.jsonl"  # git'te (acoustic, canlı)

SCRIPT = r"""
const SDS = require(process.argv[1]);
const lines = require("fs").readFileSync(process.argv[2], "utf8").split("\n").filter(Boolean);
const m = new SDS.OturumModeli();
for (const l of lines) m.uygula(JSON.parse(l.replace(/\bNaN\b/g, "null")));
const out = {
  kullanici: m.kullanici.map(u => [u.utt, u.bas, u.son, u.metin]),
  asistan: m.asistan.map(a => [a.bas, a.son, a.kesildi, a.metin]),
  isaretler: m.isaretler.map(i => [i.tur, i.t]),
  son_karar: m.sonKarar && [m.sonKarar.utt, m.sonKarar.decision, m.sonKarar.pencere && m.sonKarar.pencere.asr_text],
  durum: m.durum, bitti: m.bitti, ogeler: m.ogeler(m.son).length,
};
process.stdout.write(JSON.stringify(out));
"""


@unittest.skipIf(shutil.which("node") is None, "node yok")
class TestOturumModeli(unittest.TestCase):
    def test_real_session_matches_log(self):
        result = subprocess.run(["node", "-e", SCRIPT, str(APP_JS), str(SESSION)], capture_output=True, text=True,
                                timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        out = json.loads(result.stdout)
        events = [json.loads(line) for line in SESSION.read_text(encoding="utf-8").splitlines() if line.strip()]
        start = next(e for e in events if e["event"] == "session_start")
        speech = [e for e in events if e["event"] == "vad_event" and e["kind"] == "SPEECH_START"]
        self.assertEqual([u[0] for u in out["kullanici"]], [e["utt"] for e in speech])
        # kullanıcı sesi WAV hizasında: epoch + mikrofon ofseti + onset
        first = speech[0]
        expected = start["wav_epoch_offset_s"] + start["mic_wav_offset_s"] + first["onset_ms"] / 1000
        self.assertAlmostEqual(out["kullanici"][0][1], expected, places=6)
        self.assertTrue(all(u[2] is not None and u[2] > u[1] for u in out["kullanici"]))
        self.assertEqual(out["kullanici"][0][3], "Randevu nasıl alabilirim?")  # asr_final
        tts = [e for e in events if e["event"] == "tts_start"]
        self.assertEqual([a[3] for a in out["asistan"]], [e["text"] for e in tts])
        ends = [e for e in events if e["event"] == "tts_end"]
        self.assertEqual([a[2] for a in out["asistan"]], [not e["completed"] for e in ends])
        kinds = [k for k, _ in out["isaretler"]]
        self.assertEqual(kinds.count("kesti"), sum(e["event"] == "interrupt" for e in events))
        devam = [e for e in events if e["event"] == "decision" and e["decision"] == "IGNORE" and e["state"] == "SPEAK"]
        self.assertEqual(kinds.count("devam"), len(devam))
        last = [e for e in events if e["event"] == "decision"][-1]
        self.assertEqual(out["son_karar"][:2], [last["utt"], last["decision"]])
        self.assertTrue(out["bitti"])
        self.assertEqual(out["durum"], [e for e in events if e["event"] == "state_change"][-1]["to"])


if __name__ == "__main__":
    unittest.main()
