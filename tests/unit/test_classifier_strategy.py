"""Y3 (acoustic) / Y5 (context) canlı stratejileri: elle yazılmış ağaç modeli
(lightgbm'siz). Controller logu ve replay = compare --apply kararları."""

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compare_methods as cm  # noqa: E402
import replay_session as rs  # noqa: E402
import train_classifier as tc  # noqa: E402
from _synthetic import write_handmade_model  # noqa: E402
from modules.context import AssistantContext  # noqa: E402
from modules.decision import AsrAttempt, DecisionEngine  # noqa: E402
from modules.strategies import IGNORE, INTERRUPT, ContextStrategy, create_strategy  # noqa: E402
from test_decision_controller import ProbVAD, _Case, _probs  # noqa: E402
from test_replay import MIC0, SR, EnergyVAD, _assistant, _live_vad_events, _mic, _start, _write_session  # noqa: E402


def _snapshot(speech_ms: float, window=750, context=None):
    engine = DecisionEngine(SR, lead_ms=30)
    total = 2000
    for i in range(0, total * 16, 320):
        t = i / 16
        x = 0.2 if 1000 <= t < 1000 + speech_ms else 0.001
        engine.push_audio(np.full(320, x, dtype=np.float32), i / SR)
        if (i // 320) % 2:
            end = (i + 320) / 16
            engine.push_vad(end, 0.9 if 1000 < end <= 1000 + speech_ms else 0.05)
    engine.begin(1, 1000.0, 1250.0)
    engine.add_asr(AsrAttempt(300, "hı hı", 0.1, -0.3, 40, 0.0, 0.0))
    return engine.snapshot(window, context or AssistantContext("Kaydınız var mı?", "Kaydınız", 1, 500.0, True, False))


class TestStrategy(unittest.TestCase):
    def test_decision_follows_threshold_and_logs_details(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = write_handmade_model(Path(tmp) / "m")
            calls = []
            original = ContextStrategy.on_window

            def spy(self_, snapshot):
                calls.append(snapshot.window_ms)
                return original(self_, snapshot)

            ContextStrategy.on_window = spy
            try:
                s = create_strategy("context", model_dir=model_dir)
            finally:
                ContextStrategy.on_window = original
            self.assertEqual(calls, [300.0, 500.0, 750.0])  # açılışta her pencere modeli ısınır
            self.assertIsNone(s.last_details)  # ısınma loga/karara iz bırakmaz
            self.assertIsInstance(s, ContextStrategy)
            self.assertEqual(s.on_window(_snapshot(600)), INTERRUPT)  # voiced 600 > 400
            d = s.last_details
            self.assertGreaterEqual(d["p_interruption"], d["threshold"])
            self.assertEqual(set(d), {"model_window_ms", "p_backchannel", "p_interruption", "p_other", "threshold",
                                      "feature_ms", "predict_ms"})
            self.assertEqual(s.on_window(_snapshot(200)), IGNORE)
            self.assertLess(s.last_details["p_interruption"], s.last_details["threshold"])
            # backchannel olasılığı en yüksek olsa da yalnızca P(interruption) eşiğe bakılır
            strict = create_strategy("acoustic", model_dir=write_handmade_model(Path(tmp) / "s", threshold=0.99))
            self.assertEqual(strict.on_window(_snapshot(600)), IGNORE)
            self.assertEqual(s.model_window(612.0), 750.0)  # SPEECH_END ile erken karar: beklenen pencere
            self.assertEqual(s.describe()["model_thresholds"], {"300": 0.5, "500": 0.5, "750": 0.5})

    def test_startup_errors_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "BARGE_IN_MODEL_DIR"):
                create_strategy("context", model_dir=Path(tmp) / "yok")
            model_dir = write_handmade_model(Path(tmp) / "m")
            meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
            meta["models"]["y5_full_all_w750"]["features"] = meta["models"]["y5_full_all_w750"]["features"][:-1]
            (model_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "özellik listesi farklı"):
                create_strategy("context", model_dir=model_dir)
            only300 = write_handmade_model(Path(tmp) / "w", windows=(300.0,))
            with self.assertRaisesRegex(RuntimeError, "750"):
                create_strategy("acoustic", model_dir=only300)


class TestExcludedFeatures(unittest.TestCase):
    def test_live_strategy_follows_meta_feature_list(self):
        """Konum özellikleri dışlanmış model (yönergeli veri): canlı strateji meta'daki
        listeyi kullanır; konum değerleri karara hiç girmez. Meta tutarsızsa açılmaz."""
        from modules import features as ft

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = write_handmade_model(Path(tmp) / "m", exclude=("position",))
            s = create_strategy("context", model_dir=model_dir)
            names = s.models[750.0][2]  # (model, eşik, özellik adları)
            self.assertNotIn("ctx_ms_since_sentence_start", names)
            self.assertNotIn("ctx_spoken_words", names)
            self.assertIn("ctx_prev_is_question", names)
            self.assertEqual(len(names), len(ft.FEATURE_SETS["y5"]) - 2)
            self.assertEqual(s.on_window(_snapshot(600)), INTERRUPT)
            meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
            meta["excluded_groups"] = []  # liste meta ile uyuşmuyor
            (model_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "özellik listesi farklı"):
                create_strategy("context", model_dir=model_dir)
        self.assertEqual(ft.variant_features("y5", "no_energy", ("position",)),
                         tuple(n for n in ft.FEATURE_SETS["y5"] if n not in ft.DROP_GROUPS["energy"] + ft.DROP_GROUPS["position"]))
        with self.assertRaises(ValueError):
            ft.variant_features("y5", "full", ("yok",))


class TestControllerLogs(_Case):
    def test_decision_window_logs_probabilities(self):
        model_dir = write_handmade_model(self.tmpdir / "m")
        probs = _probs(10, 30, 45)  # ~960 ms ses
        from _fakes import FakeASR, ScriptedMic

        h = self.make(strategy=ContextStrategy(model_dir=model_dir), mic=ScriptedMic(0), vad=ProbVAD(probs),
                      asr=FakeASR(texts=("birinci", "dur")), llm_kwargs={"sentences": ("Uzun bir cevap cümlesi.",)},
                      tts_kwargs={"audio_s": 5.0})
        records = self.speak_then_run(h, probs)
        windows = self.events(records, "decision_window")
        self.assertEqual(len(windows), 3)
        for w in windows:
            self.assertIn("p_interruption", w["strategy_details"])
            self.assertEqual(w["strategy_details"]["threshold"], 0.5)
            self.assertGreaterEqual(w["strategy_details"]["feature_ms"], 0.0)
            self.assertGreaterEqual(w["timing"]["chunk_wait_ms"], 0.0)  # gecikme ayrımı
            self.assertLess(w["timing"]["chunk_wait_ms"], 20.0 + 1e-6)  # en fazla bir chunk
            self.assertIn("queue_ms", w["timing"])
        decision = [r for r in self.events(records, "decision") if r.get("source") == "window"][-1]
        self.assertEqual(decision["decision"], INTERRUPT)
        self.assertIn("p_interruption", decision["strategy_details"])
        start = self.events(records, "session_start")[0]
        self.assertEqual(start["model_dir"], str(model_dir))


class TestReplayMatchesCompare(unittest.TestCase):
    def test_replay_strategy_equals_apply_model(self):
        bursts = [(2000, 2350), (5000, 6300), (9000, 9300), (12000, 13500), (16000, 16450)]
        mic = _mic(20000, bursts)
        events = [_start("never")] + _assistant(MIC0 + 0.5, MIC0 + 19.5, MIC0 + 0.5, 19000.0) + _live_vad_events(mic)
        asr = rs.ModelAsr(150.0, SR, transcribe=lambda a: SimpleNamespace(text="hı hı", no_speech_prob=0.1,
                                                                          avg_logprob=-0.3))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stem = _write_session(tmp, "20990101_130000", mic, events)
            model_dir = write_handmade_model(tmp / "m")
            labels = {(stem.name, i): "interruption" for i in range(1, 6)}
            samples, _ = tc.build_dataset([stem], labels, {}, lambda s: asr, EnergyVAD)
            tc.write_dataset(tmp / "d", samples, tc.Counter(), {})
            samples = tc.read_dataset(tmp / "d" / "dataset.csv")  # CSV gidiş-dönüşü dahil
            session = rs.load_session(stem)
            cfg = rs.session_config(session.start, {})
            trace = rs.run_vad(session.mic, cfg, EnergyVAD)
            for strategy, name in (("acoustic", "y3"), ("context", "y5")):
                applied = cm.apply_model(samples, model_dir, name)
                rows = rs.replay_session(session, cfg, strategy, asr, trace=trace, model_dir=model_dir)
                replayed = {(stem.name, r["live_utt"], w): v["decision"] for r in rows for w, v in r["windows"].items()}
                self.assertEqual(len(applied), 15)
                self.assertEqual({k: v[0] for k, v in applied.items()}, {k: replayed[k] for k in applied})
                self.assertEqual({v[0] for v in applied.values()}, {INTERRUPT, IGNORE})  # iki karar da var
                self.assertEqual(rows[0]["model"], "m")
                applied_750 = {k[1]: v[1] for k, v in applied.items() if k[2] == 750.0}
                for r in rows:
                    if r["p_interruption"] is not None:
                        self.assertAlmostEqual(r["p_interruption"], applied_750[r["live_utt"]], places=6)


class TestApplyMode(unittest.TestCase):
    def test_apply_report_and_overlap_guard(self):
        from _synthetic import synthetic_samples
        from test_llm_judge import FakeJudge

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            model_dir = write_handmade_model(tmp / "demo", note=tc.DEMO_NOTE, variants=("full", "no_energy"))
            train = synthetic_samples(n_sessions=1, per_class=4)
            test = [dict(x, session="test", asr_text="dur" if x["label"] == "interruption" else "evet",
                         ctx_prev_sentence="", ctx_current_spoken="") for x in synthetic_samples(1, 3, seed=5)]
            tc.write_dataset(model_dir, train, tc.Counter(), {})
            tc.write_dataset(tmp / "veri", test, tc.Counter(), {})
            with mock_judge(FakeJudge()):
                result, out = _quiet(cm.main, [str(model_dir), "--apply", str(tmp / "veri"), "--y4", "--out", str(tmp / "c")])
            self.assertIn(tc.DEMO_NOTE, result["report"])
            self.assertIn("eğitimde KULLANILMADI", result["report"])
            self.assertEqual({r["method"] for r in result["rows"]},
                             set(cm.METHODS) | {"Y4", "Y3 enerjisiz", "Y5 enerjisiz"})
            # eşikten bağımsız ayırma gücü: Y2 ve her model/varyant için, tahminlerle tutarlı
            scored = {(r["method"], r["window_ms"]): r for r in result["rows"] if "auc" in r}
            self.assertEqual({m for m, _ in scored}, {"Y2 öğrenilen", "Y3", "Y5", "Y3 enerjisiz", "Y5 enerjisiz"})
            test_rows = tc.read_dataset(tmp / "veri" / "dataset.csv")
            for v, m in (("full", "Y5"), ("no_energy", "Y5 enerjisiz")):
                applied = cm.apply_model(test_rows, model_dir, "y5", v)
                part = [x for x in test_rows if x["window_ms"] == 750.0]
                auc, pos, neg = cm.roc_auc([applied[(x["session"], x["utt"], 750.0)][1] for x in part],
                                           [x["label"] == "interruption" for x in part])
                self.assertEqual((scored[(m, 750.0)]["auc"], scored[(m, 750.0)]["auc_pos"]), (auc, pos))
                self.assertEqual(pos + neg, 9)
            self.assertIn("ROC-AUC", result["report"])
            self.assertIn("Y5 enerjisiz (p)", result["report"])
            self.assertIn("stratified_5fold", result["report"])
            y5 = next(r for r in result["rows"] if r["method"] == "Y5" and r["window_ms"] == 750.0)
            applied = cm.apply_model(tc.read_dataset(tmp / "veri" / "dataset.csv"), model_dir, "y5")
            self.assertEqual(y5["catch_x"], sum(v[0] == INTERRUPT for k, v in applied.items()
                                                if k[2] == 750.0 and k[1] in {x["utt"] for x in test if x["label"] == "interruption"}))
            with open(tmp / "c" / "demo__veri_samples.csv", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 9 * 3)
            self.assertEqual({r["Y4"] for r in rows if r["window_ms"] == "750.0"}, {INTERRUPT, IGNORE})
            self.assertIn("| test | 1 | backchannel | evet |", result["report"])  # W750 metni
            tc.write_dataset(tmp / "ayni", train, tc.Counter(), {})
            with self.assertRaisesRegex(SystemExit, "eğitimde de var"):
                _quiet(cm.main, [str(model_dir), "--apply", str(tmp / "ayni"), "--out", str(tmp / "c")])


@contextlib.contextmanager
def mock_judge(judge):
    original = cm.make_judge
    cm.make_judge = lambda: judge
    try:
        yield
    finally:
        cm.make_judge = original


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        result = fn(*a, **k)
    return result, out.getvalue()


if __name__ == "__main__":
    unittest.main()
