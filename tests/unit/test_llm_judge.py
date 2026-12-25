"""modules/llm_judge.py ve compare_methods Y4 satırı: sahte Ollama ile."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compare_methods as cm  # noqa: E402
from _synthetic import synthetic_samples  # noqa: E402
from config import SETTINGS  # noqa: E402
from modules import llm_judge as lj  # noqa: E402


class _Response:
    def __init__(self, content):
        self.content = content
        self.closed = False

    def json(self):
        return {"message": {"content": self.content}}

    def close(self):
        self.closed = True


class FakeLLM:
    def __init__(self, answers, model="gemma3:4b"):
        self.answers = list(answers)
        self.model = model
        self.payloads = []
        self.warmups = 0

    def warmup(self):
        self.warmups += 1
        return 0.01

    def _post(self, payload, stream):
        self.payloads.append(payload)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return _Response(answer)


class TestParse(unittest.TestCase):
    def test_only_exact_labels(self):
        for raw, label in (("interruption", "interruption"), ("Backchannel.", "backchannel"), (" other\n", "other"),
                           ('"interruption"', "interruption")):
            self.assertEqual(lj.parse_label(raw), label, raw)
        for raw in ("", "Bu bir backchannel", "backchannel/other", "kesme", "interrupt"):
            self.assertIsNone(lj.parse_label(raw), raw)

    def test_prompt_mentions_missing_text(self):
        prompt = lj.build_prompt("Kaydınız var mı?", "Kaydınız varsa", "")
        self.assertIn("METİN ÇIKARILAMADI", prompt)
        self.assertIn('"Kaydınız var mı?"', prompt)
        self.assertIn('"Kaydınız varsa"', prompt)
        self.assertIn('"dur bir dakika"', lj.build_prompt(None, "", "dur bir dakika"))
        self.assertIn("(yok;", lj.build_prompt(None, "", "x"))


class TestJudge(unittest.TestCase):
    def test_statuses_cache_and_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "c.jsonl"
            fake = FakeLLM(["interruption", "evet bence backchannel", RuntimeError("Ollama'ya bağlanılamadı"), "other"])
            judge = lj.LLMJudge(cache_path=cache, llm=fake)
            a = judge.judge("Soru mu?", "Devam", "dur")
            b = judge.judge("Soru mu?", "Devam", "hı hı")
            c = judge.judge(None, "", "")
            self.assertEqual((a.status, a.label, b.status, b.label, c.status), ("ok", "interruption", "invalid", None, "error"))
            self.assertEqual(b.raw, "evet bence backchannel")  # ham çıktı saklanır
            self.assertIn("bağlanılamadı", c.error)
            self.assertEqual(fake.warmups, 1)
            self.assertGreaterEqual(a.response_ms, 0.0)
            p = fake.payloads[0]
            self.assertEqual((p["options"]["temperature"], p["options"]["num_predict"], p["stream"]), (0.0, 8, False))
            self.assertEqual(lj.decision(a), "INTERRUPT")
            self.assertIsNone(lj.decision(b))
            self.assertIsNone(lj.decision(c))
            self.assertEqual(lj.decision(lj.Judgement("ok", "other", "other", 1.0)), "IGNORE")
            # hata önbelleğe alınmaz: yeniden denenir
            self.assertEqual(judge.judge(None, "", "").label, "other")
            # yeni örnek önbellekten okur, Ollama'ya gitmez, ilk ölçülen süreyi taşır
            again = lj.LLMJudge(cache_path=cache, llm=FakeLLM([]))
            cached = again.judge("Soru mu?", "Devam", "dur")
            self.assertEqual((cached.cached, cached.label, cached.response_ms), (True, "interruption", a.response_ms))
            self.assertEqual(again.judge("Soru mu?", "Devam", "hı hı").status, "invalid")

    def test_default_model_from_settings(self):
        self.assertEqual(lj.LLMJudge(cache_path=None).model, SETTINGS.llm_model)


class FakeJudge:
    """asr_text'e göre: 'dur' -> interruption, 'x' -> geçersiz, 'e' -> hata, diğer -> backchannel."""

    def judge(self, prev, current, text):
        if text == "x":
            return lj.Judgement("invalid", None, "bilmiyorum", 900.0)
        if text == "e":
            return lj.Judgement("error", None, "", None, error="Timeout")
        return lj.Judgement("ok", "interruption" if text == "dur" else "backchannel", "", 800.0)


class TestCompareY4(unittest.TestCase):
    def test_y4_row_counts_invalid_and_errors_separately(self):
        samples = synthetic_samples(n_sessions=2, per_class=3, windows=(500.0, 750.0))
        for i, s in enumerate(samples):
            text = "dur" if s["label"] == "interruption" else "hı hı"
            s.update(ctx_prev_sentence="", ctx_current_spoken="", asr_text=text)
            if s["utt"] == 1:
                s["asr_text"] = "x"
            if s["utt"] == 2:
                s["asr_text"] = "e"
        oof = [{"set": n, "session": s["session"], "utt": str(s["utt"]), "window_ms": str(s["window_ms"]),
                "decision": "IGNORE", "pred_class": "backchannel", "predict_ms": "0.1", "p_interruption": "0.2"} for s in samples for n in ("y3", "y5")]
        details = []
        rows, _ = cm.compare(samples, oof, 0.85, judge=FakeJudge(), y4_details=details)
        y4 = [r for r in rows if r["method"] == "Y4"]
        self.assertEqual([r["window_ms"] for r in y4], [750.0])  # yalnızca 750 ms penceresi
        r = y4[0]
        self.assertEqual((r["y4_total"], r["y4_invalid"], r["y4_error"], r["n"]), (18, 1, 1, 16))
        self.assertEqual((r["catch_x"], r["catch_n"]), (r["catch_n"], r["catch_n"]))
        self.assertEqual(r["false_stop_x"], 0)
        self.assertGreaterEqual(r["latency_median_ms"], 800.0 + 719.0)  # kesim + yanıt süresi
        self.assertEqual(len(details), 18)
        report = cm.render({"data": {"n_utterances": 18, "sessions": {}, "labels": {}, "cue_types": {}},
                            "target_catch": 0.85, "models": {}}, [("full", "all", rows, [])])
        self.assertIn("Y4 (geçerli 16/18; geçersiz 1, hata 1)", report)
        self.assertIn("Y4 LLM yanıt süresi", report)


if __name__ == "__main__":
    unittest.main()
