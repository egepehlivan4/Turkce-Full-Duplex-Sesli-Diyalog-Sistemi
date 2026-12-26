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
  durum: m.durum, bitti: m.bitti, cakisma: m.cakismalar(m.son),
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
        interrupts = [e for e in events if e["event"] == "interrupt"]
        self.assertEqual(kinds.count("kes"), sum(e["counted_as"] == "SPEAK" for e in interrupts))  # "Sustu"
        self.assertEqual(kinds.count("iptal"), sum(e["counted_as"] == "THINKING" for e in interrupts))
        self.assertEqual(kinds.count("kes"), 1)
        # çakışma bandı: kullanıcı ve asistan bloklarının kesişimi (loglardan)
        self.assertTrue(out["cakisma"])
        for s, e in out["cakisma"]:
            self.assertTrue(any(u[1] <= s and e <= u[2] for u in out["kullanici"]))
        devam = [e for e in events if e["event"] == "decision" and e["decision"] == "IGNORE" and e["state"] == "SPEAK"]
        self.assertEqual(kinds.count("devam"), len(devam))
        # kart: asistan konuşurken verilen son karar; "yanıtı iptal" (pre_audio) yerini almaz
        self.assertEqual([e["source"] for e in events if e["event"] == "decision"][-1], "pre_audio")
        last = [e for e in events if e["event"] == "decision" and e["source"] != "pre_audio"][-1]
        self.assertEqual(out["son_karar"][:2], [last["utt"], last["decision"]])
        self.assertTrue(out["bitti"])
        self.assertEqual(out["durum"], [e for e in events if e["event"] == "state_change"][-1]["to"])


HELPERS = r"""
const SDS = require(process.argv[1]);
const out = {};
// görsel ölçek: sessizlik 0, en yüksek 1; dijital sıfır/dolgu (-100) hesaba girmez
const mic = Array(200).fill(-100).concat(Array(300).fill(-66), Array(60).fill(-40), Array(10).fill(-18));
out.olcek = SDS.olcekHesapla(mic, "mic");
out.sessiz = SDS.olcekle(-66, out.olcek); out.fisilti = SDS.olcekle(-50, out.olcek); out.tepe = SDS.olcekle(-18, out.olcek);
out.sifir = SDS.olcekle(-100, out.olcek); out.az = SDS.olcekHesapla([-30, -20], "mic");
// etiketler: art arda gelenler ayrı satıra, sığmayan yazısız
out.etiket = SDS.etiketYerlestir([{x: 0, w: 100}, {x: 50, w: 100}, {x: 60, w: 100}, {x: 70, w: 100}, {x: 400, w: 100}], 8, 3);
// karar metinleri
const y3 = {decision: "INTERRUPT", source: "window", decision_latency_ms: 742, pencere: {asr_text: "2"},
  strategy_details: {p_interruption: 0.93, p_backchannel: 0.05, p_other: 0.02, threshold: 0.73}};
out.y3 = SDS.kararAciklama(y3, {strategy: "acoustic"});
out.y3d = SDS.kararAciklama({...y3, decision: "IGNORE", pencere: {asr_text: "Evet."},
  strategy_details: {p_interruption: 0.01, p_backchannel: 0.98, p_other: 0.01, threshold: 0.73}}, {strategy: "acoustic"});
out.y2 = SDS.kararAciklama({decision: "INTERRUPT", source: "window", voiced_ms: 640, decision_latency_ms: 720}, {strategy: "duration", barge_in_min_duration_ms: 600});
out.y2d = SDS.kararAciklama({decision: "IGNORE", source: "window", voiced_ms: 416}, {strategy: "duration"});
out.y1 = SDS.kararAciklama({decision: "INTERRUPT", source: "speech_start"}, {strategy: "vad_only"});
out.iptal = SDS.kararAciklama({decision: "INTERRUPT", source: "pre_audio", decision_latency_ms: 292}, {strategy: "acoustic"});
out.kesik = SDS.kesikMetin("Tekrar aradığınız için teşekkür ederim.", 500, 2000);
out.tarih = SDS.oturumTarihi("20261225_225220"); out.deneyTarih = SDS.oturumTarihi("K01-alistirma-20261226_101500"); out.sa = SDS.sa(31.7); out.tr = SDS.tr(0.734);
process.stdout.write(JSON.stringify(out));
"""


@unittest.skipIf(shutil.which("node") is None, "node yok")
class TestHelpers(unittest.TestCase):
    def test_scale_labels_decision_text(self):
        r = subprocess.run(["node", "-e", HELPERS, str(APP_JS)], capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        o = json.loads(r.stdout)
        self.assertEqual(o["olcek"]["taban"], -60)  # gürültü (-66) + 6 dB
        self.assertEqual((o["sessiz"], o["sifir"]), (0, 0))  # sessizlik konuşma gibi görünmez
        self.assertGreater(o["fisilti"], 0.2)  # sessiz konuşma da görünür
        self.assertEqual(o["tepe"], 1)
        self.assertEqual(o["az"], {"taban": -60, "tepe": -20})  # veri azken sabit ölçek
        self.assertEqual(o["etiket"], [0, 1, 2, None, 0])
        self.assertEqual((o["y3"]["baslik"], o["y3"]["aciklama"]), ("Sustu", "“2” diye duyduğu sesi söz kesme saydı."))
        self.assertEqual(o["y3"]["olasilik"], {"p": 0.93, "esik": 0.73})
        self.assertEqual((o["y3d"]["baslik"], o["y3d"]["aciklama"]), ("Konuşmaya devam etti", "“Evet.” sesini geri bildirim saydı."))
        self.assertEqual(o["y2"]["aciklama"], "Ses 640 ms sürdü, eşik 600 ms: söz kesme saydı.")
        self.assertEqual((o["y2"]["olasilik"], o["y2"]["kural"]), (None, {"deger": 640, "esik": 600}))
        self.assertEqual(o["y2d"]["aciklama"], "Ses 416 ms sürdü, eşik 600 ms: kısa olduğu için devam etti.")
        self.assertIsNone(o["y1"]["olasilik"])
        self.assertIn("her sesi söz kesme sayar", o["y1"]["aciklama"])
        self.assertEqual((o["iptal"]["tur"], o["iptal"]["baslik"], o["iptal"]["sure"]), ("iptal", "Yanıtı iptal etti", 292))
        self.assertEqual(o["kesik"], "Tekrar ara–")  # 39 harfin %25i: 10
        self.assertEqual(o["deneyTarih"], {"gun": "26 Aralık", "saat": "10.15", "kod": "K01", "asama": "alistirma"})
        self.assertEqual((o["tarih"], o["sa"], o["tr"]), ({"gun": "25 Aralık", "saat": "22.52"}, "0.31", "0,73"))



@unittest.skipIf(shutil.which("node") is None, "node yok")
class TestKararHucresi(unittest.TestCase):
    def test_other_not_counted_as_false_stop(self):
        script = ("const SDS = require(process.argv[1]); const out = {};"
                  "for (const e of ['backchannel','interruption','other']) for (const k of ['INTERRUPT','IGNORE'])"
                  " out[e + ':' + k] = SDS.kararHucresi(k, e);"
                  "process.stdout.write(JSON.stringify(out));")
        r = subprocess.run(["node", "-e", script, str(APP_JS)], capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        self.assertEqual((out["backchannel:INTERRUPT"]["sayim"], out["backchannel:INTERRUPT"]["yanlis"]), ("yanlis_susma", True))
        self.assertFalse(out["backchannel:IGNORE"]["yanlis"])
        self.assertEqual((out["interruption:IGNORE"]["sayim"], out["interruption:IGNORE"]["yanlis"]), ("yakalama", True))
        for k in ("INTERRUPT", "IGNORE"):  # other: yanlış susmaya sayılmaz, kırmızı değil (compare_methods.py)
            self.assertEqual((out[f"other:{k}"]["sayim"], out[f"other:{k}"]["yanlis"]), (None, False))


if __name__ == "__main__":
    unittest.main()
