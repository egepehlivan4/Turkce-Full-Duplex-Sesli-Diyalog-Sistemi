"""Deney modu (sahte donanım): kod/onam/ses/alıştırma/A/mola/B/bitiş akışı,
sıra dengeleme, etik onay kapısı, kartlar (asistan konuşurken, cümlede >= 3 sn),
katılımcı ekranına metin/yöntem gitmemesi, yarıda kesme ve kaldığı yerden devam."""

import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from _fakes import FakeASR, FakeLLM, FakeSpeaker, FakeTTS, ResourceMonitor, ScriptedVAD
from modules import secure_store as ss
from modules.strategies import DurationStrategy, VadOnlyStrategy
from test_ui_live import LoopMic
from ui import experiment as ex
from ui.events import EventBus
from ui.server import ApiError

PW = "deney-parolasi-2026"


class ResetVAD(ScriptedVAD):
    def reset(self):
        self._n, self._in_speech, self._events = 0, False, []


class Factory:
    def __call__(self):
        mon = ResourceMonitor()
        return {"mic": LoopMic(), "vad": ResetVAD({5: "SPEECH_START", 20: "SPEECH_END"}),
                "asr": FakeASR(texts=("gizli kullanıcı sözü",)),
                "llm": FakeLLM(mon, sentences=("Uzun asistan cümlesi.",)), "tts": FakeTTS(mon, audio_s=5.0),
                "speaker": FakeSpeaker(mon)}


def strategies(name):
    return {"vad_only": VadOnlyStrategy, "duration": DurationStrategy, "context": DurationStrategy,
            "acoustic": DurationStrategy}[name]()


class _Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.vault = ss.Vault.create(self.root / "deney", PW)
        self.bus = EventBus()

    def tearDown(self):
        self.tmp.cleanup()

    def app(self, ethics="Örnek Üniv. Etik Kurulu, 2026/01"):
        (self.root / "sessions").mkdir(exist_ok=True)
        return ex.ExperimentApp(self.bus, self.vault, experiment_dir=self.root / "deney", ethics=ethics,
                                session_s=2.0, free_s=0.6, practice_s=1.2, checkpoint_s=0.5,
                                components_factory=Factory(), strategy_factory=strategies,
                                output_name=lambda: "AirPods", load_async=False, sessions_dir=self.root / "sessions")

    def wait_done(self, app, timeout=8.0):
        deadline = time.time() + timeout
        while app.running and time.time() < deadline:
            time.sleep(0.02)
        app._thread.join(3)
        self.assertFalse(app.running)


class TestFlow(_Case):
    def test_full_flow_interrupt_and_resume(self):
        with contextlib.redirect_stdout(io.StringIO()):
            app = self.app()
            sub, _ = self.bus.subscribe()
            with self.assertRaisesRegex(ApiError, "kod biçimi"):
                app.open_participant({"kod": "Ayşe Yılmaz", "mod": "katilimci"})
            self.assertEqual(app.open_participant({"kod": "k01", "mod": "katilimci"})["adim"], "onam")
            with self.assertRaises(ApiError) as cm:
                app.get_routes["/api/oturumlar"]({})  # deney açıkken diğer ekranlar kapalı
            self.assertEqual(cm.exception.status, 423)
            with self.assertRaises(ApiError):
                app.post_routes["/api/baslat"]({"yontem": "vad_only"})
            with self.assertRaises(ApiError):
                app.consent({})
            app.consent({"onay": True})
            self.assertTrue(app.sound_test({"tur": "mikrofon"})["tamam"])
            app.sound_test({"tur": "hoparlor"})
            app.sound_done({})
            # alıştırma: süre dolunca biter
            app.start_step({})
            st = app.experiment_status({})
            self.assertTrue(st["oturum"]["calisiyor"])
            self.assertNotIn("yontem", json.dumps(st))  # katılımcı ekranına yöntem gitmez
            self.assertIsNone(app.status({})["oturum"]["yontem"])
            self.wait_done(app)
            self.assertEqual(app.flow.step("alistirma")["durum"], "tamam")
            self.assertNotEqual(app.components["llm"].system_prompt, app.prompt)  # istem geri alındı
            # A: araştırmacı yarıda keser -> eksik, yeniden yapılır
            app.start_step({})
            time.sleep(0.3)
            app.end_step("kes")
            self.assertEqual(app.flow.step("A")["durum"], "yarim")
            self.assertEqual(app.flow.step("A")["denemeler"][-1]["durum"], "eksik")
            with self.assertRaises(ApiError):
                app.start_step({})
            app.retry_step({})
            app.start_step({})
            self.wait_done(app)
            self.assertEqual(app.flow.step("A")["durum"], "tamam")
            app.continue_step({})  # mola
            # B sürerken program kapanır (Ctrl+C)
            app.start_step({})
            time.sleep(0.3)
            app.close()
            self.assertEqual(app.flow.step("B")["denemeler"][-1]["sebep"], "kapanis")
            p = app.flow

        # katılımcı ekranına giden olaylar: yalnızca deney_* (metin, karar yok)
        names = set()
        while not sub.queue.empty():
            names.add(sub.queue.get_nowait()[1]["event"])
        self.assertTrue(names <= {"ui_reset", "deney_durum", "deney_kart", "deney_serbest", "deney_bitti"}, names)
        self.assertIn("deney_kart", names)

        # yeniden başlat: kaldığı yerden; B eksik bırakılıp bitirilir
        with contextlib.redirect_stdout(io.StringIO()):
            app2 = self.app()
            r = app2.open_participant({"kod": "K01", "mod": "katilimci"})
            self.assertEqual((r["devam"], r["adim"]), (True, "B"))
            app2.skip_step({})
            app2.continue_step({})  # bitiş
            self.assertIsNone(app2.flow.current())
            app2.close_flow({"parola": PW})
            app2.get_routes["/api/oturumlar"]({})  # kilit kalktı
            app2.close()

        d = self.root / "deney" / "K01"
        state = json.loads((d / ex.STATE_FILE).read_text(encoding="utf-8"))
        self.assertEqual(state["adimlar"]["B"]["durum"], "atlandi")
        files = sorted(x.name for x in d.iterdir())
        self.assertTrue(all(n.endswith(".enc") or n == ex.STATE_FILE for n in files), files)
        self.assertEqual(sum(n.endswith(".jsonl.enc") for n in files), 4)  # alıştırma, A (2 deneme), B
        for f in d.iterdir():
            self.assertNotIn("gizli".encode(), f.read_bytes())
        # A ve B aynı ayarlar; kartlar logda niyetiyle
        starts, cards = {}, []
        for f in d.glob("*.jsonl.enc"):
            events, _, _ = self.vault.read_jsonl(f)
            s = next(e for e in events if e["event"] == "session_start")
            starts[s["deney_asama"]] = s
            cards += [e for e in events if e["event"] == "deney_kart"]
        keys = ("deney_kartlar", "deney_sure_s", "deney_serbest_s", "deney_istem", "deney_senaryo", "deney_kart_kalan_s")
        self.assertEqual({k: starts["A"][k] for k in keys}, {k: starts["B"][k] for k in keys})
        self.assertEqual(starts["A"]["strategy"], {"vad_only": "vad_only", "context": "duration"}[p.data["sira"][0]])
        self.assertTrue(cards)
        self.assertTrue(all(c["cumlede_kalan_s"] >= 3.0 and c["niyet"] in ("backchannel", "interruption") for c in cards))


class TestGates(_Case):
    def test_ethics_gate_team_mode_and_balance(self):
        with contextlib.redirect_stdout(io.StringIO()):
            app = self.app(ethics="")
            with self.assertRaisesRegex(ApiError, "Etik kurul"):
                app.open_participant({"kod": "K01", "mod": "katilimci"})
            app.open_participant({"kod": "E01", "mod": "ekip"})  # ekip denemesi onaysız açılır
            self.assertIsNone(app.flow.data["etik_onay"])
            app.close_flow({"parola": PW})
            with self.assertRaises(ApiError):
                app.open_participant({"kod": "K02", "mod": "ekip"})  # mod/kod uyuşmazlığı
            app.close()
            app = self.app()
            orders = []
            for code in ("K01", "K02", "K03", "K04"):
                app.open_participant({"kod": code, "mod": "katilimci"})
                orders.append(tuple(app.flow.data["sira"]))
                app.close_flow({"parola": PW})
            app.close()
        self.assertEqual(orders.count(("vad_only", "context")), 2)
        self.assertEqual(orders.count(("context", "vad_only")), 2)
        self.assertNotEqual(orders[0], orders[1])

    def test_recover_marks_running_attempt_incomplete(self):
        d = self.root / "deney"
        p = ex.Participant.create(d, "K09", "katilimci", ["vad_only", "context"], "onay")
        p.step("A")["denemeler"].append({"oturum": "K09-A-x", "durum": "suruyor"})
        p.step("A")["durum"] = "suruyor"
        p.save()
        q = ex.Participant.load(d / "K09" / ex.STATE_FILE)
        self.assertEqual((q.step("A")["durum"], q.step("A")["denemeler"][0]["durum"]), ("yarim", "eksik"))


class TestRunnerCards(unittest.TestCase):
    def test_card_needs_three_seconds_left_one_per_turn(self):
        published = []

        class C:
            class logger:
                t = [0.0]
                logs = []

                @classmethod
                def elapsed(cls, _):
                    return cls.t[0]

                @classmethod
                def log(cls, event, **f):
                    cls.logs.append((event, f))
            store = None

        r = ex.Runner(C, ("geri_bildirim", "kes_sor"), 100.0, 10.0, 0, 3.0, published.append, lambda: None)
        r.observe({"event": "session_start", "elapsed_s": 0.0})
        r.observe({"event": "tts_start", "sound_start_s": 1.0, "duration_ms": 3200, "utt": 1})
        C.logger.t[0] = 1.6  # 2,6 sn kaldı: kart yok
        r.step()
        self.assertIsNone(r.card)
        r.observe({"event": "tts_end"})
        r.observe({"event": "tts_start", "sound_start_s": 5.0, "duration_ms": 6000, "utt": 2})
        C.logger.t[0] = 5.6
        r.step()
        self.assertEqual(r.card["id"], "geri_bildirim")
        r.observe({"event": "vad_event", "kind": "SPEECH_START", "elapsed_s": 6.0})
        C.logger.t[0] = 7.3
        r.step()
        self.assertIsNone(r.card)  # konuştuktan 1,2 sn sonra kapandı
        C.logger.t[0] = 7.6
        r.step()
        self.assertIsNone(r.card)  # aynı turda ikinci kart yok
        C.logger.t[0] = 91.0  # serbest bölüm: kart yok
        r.observe({"event": "tts_start", "sound_start_s": 90.5, "duration_ms": 6000, "utt": 3})
        r.step()
        self.assertTrue(r.free)
        self.assertIsNone(r.card)


if __name__ == "__main__":
    unittest.main()
