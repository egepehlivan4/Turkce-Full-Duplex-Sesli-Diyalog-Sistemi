"""train_and_compare: oturum bulma, adımların komutları (sahte çalıştırıcı;
gerçek compare_methods CSV biçimi), özet ve az veri uyarıları."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compare_methods as cm  # noqa: E402
import train_and_compare as tac  # noqa: E402
from _synthetic import synthetic_samples  # noqa: E402
from test_compare_methods import _oof  # noqa: E402


def _labels(path: Path, rows: list) -> None:
    path.write_text("session,utt,onset_ms,label,labeler\n" + "".join(f"{r}\n" for r in rows), encoding="utf-8")


class _Env:
    def __init__(self, tmp: Path):
        self.labels, self.sessions = tmp / "labels", tmp / "sessions"
        self.models, self.out = tmp / "models", tmp / "compare"
        for d in (self.labels, self.sessions):
            d.mkdir()

    def session(self, name, n_labels=12, wav=True):
        _labels(self.labels / f"{name}_yonerge.csv",
                [f"{name},{i},{1000 * i},backchannel,yonerge" for i in range(1, n_labels + 1)])
        (self.sessions / f"{name}.jsonl").write_text("", encoding="utf-8")
        if wav:
            (self.sessions / f"{name}.wav").write_bytes(b"")

    def argv(self, *extra):
        return ["--labels-dir", str(self.labels), "--sessions-dir", str(self.sessions), "--models-dir",
                str(self.models), "--out", str(self.out), "--name", "t", *extra]


def _fake_runner(env, sessions: dict, warnings: list, small=None):
    calls = []

    def run(cmd):
        calls.append(cmd)
        tool = Path(cmd[1]).name
        if tool == "train_classifier.py":
            d = env.models / "t"
            d.mkdir(parents=True)
            meta = {"target_catch": 0.85, "warnings": warnings, "variants": ["full", "no_energy"],
                    "settings": {"git_commit": "abc", "excluded_small": small or {}, "min_session_samples": 10},
                    "data": {"n_utterances": sum(sessions.values()), "sessions": sessions, "labels": {"interruption": 4},
                             "cue_types": {}, "skipped": {}},
                    "models": {"a": {"threshold_source": "stratified_5fold"}}}
            (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        elif tool == "compare_methods.py":
            samples = synthetic_samples(n_sessions=3, per_class=4)
            oof = [dict(r, variant=v, subset="all") for v in ("full", "no_energy")
                   for r in _oof(samples, lambda name, s: "INTERRUPT" if s["label"] == "interruption" else "IGNORE")]
            rows = []
            for v in ("full", "no_energy"):
                rows += cm.compare(samples, oof, 0.85, v, "all")[0]
            cm.write_outputs(env.out, "t", "# rapor", rows)  # gerçek CSV biçimi
    return run, calls


class TestFindSessions(unittest.TestCase):
    def test_valid_missing_and_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = _Env(Path(tmp))
            env.session("20990101_100000")
            env.session("20990101_110000", wav=False)
            env.session("20990101_120000", n_labels=0)
            _labels(env.labels / "20990101_100000_ege.csv", ["20990101_100000,1,1000,backchannel,ege"])  # yönergeli değil
            found, missing = tac.find_sessions(env.labels, env.sessions)
            self.assertEqual(found, ["20990101_100000"])
            self.assertEqual(missing, {"20990101_110000": "dosya yok: .wav", "20990101_120000": "etiket yok"})


class TestPipeline(unittest.TestCase):
    def test_two_sessions_train_compare_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = _Env(Path(tmp))
            for name in ("20990101_100000", "20990101_110000", "20990101_130000"):
                env.session(name)
            env.session("20990101_120000", wav=False)
            run, calls = _fake_runner(env, {"20990101_100000": 12, "20990101_110000": 12},
                                      ["yalnızca 24 örnek (< 100)"], small={"20990101_130000": 3})
            with contextlib.redirect_stdout(io.StringIO()):
                result = tac.main(env.argv("--y4"), runner=run)
            train, compare = calls
            self.assertEqual(train[2:5], ["20990101_100000", "20990101_110000", "20990101_130000"])
            self.assertIn("--drop-features", train)
            self.assertEqual(train[train.index("--labeler") + 1], "yonerge")
            self.assertEqual(compare[2], str(env.models / "t"))
            self.assertIn("--y4", compare)
            s = result["summary"]
            self.assertTrue(s.startswith("# " + tac.HEADER))
            self.assertIn("**UYARI: SONUÇLAR GÜVENİLİR DEĞİL**", s)
            self.assertIn("yalnızca 24 örnek (< 100)", s)
            self.assertIn("dışarıda: 20990101_120000 (dosya yok: .wav)", s)
            self.assertIn("dışarıda: 20990101_130000 (3 geçerli örnek < 10)", s)
            self.assertIn("stratified_5fold", s)
            self.assertIn("| yöntem (enerjili) |", s)
            self.assertIn("| yöntem (enerjisiz) |", s)
            self.assertIn("| Y5 | 0/12 | 12/12 | 1.00 (12/24) | - | - | - |", s)  # W750; no_answer bölümü yok
            self.assertEqual(result["path"], env.out / "t_ozet.md")
            self.assertEqual(result["path"].read_text(encoding="utf-8"), s)

    def test_single_session_skips_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = _Env(Path(tmp))
            env.session("20990101_100000")
            run, calls = _fake_runner(env, {"20990101_100000": 12}, ["yalnızca 1 oturum (< 3); LOSO güvenilir değil"])
            with contextlib.redirect_stdout(io.StringIO()):
                result = tac.main(env.argv(), runner=run)
            self.assertEqual([Path(c[1]).name for c in calls], ["train_classifier.py"])
            self.assertIn("başarı oranı HESAPLANMADI", result["summary"])
            self.assertIn("Karşılaştırma yapılmadı", result["summary"])
            self.assertNotIn("yakalama,", result["summary"])

    def test_no_sessions_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = _Env(Path(tmp))
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit, "yönergeli oturum yok"):
                tac.main(env.argv(), runner=lambda cmd: self.fail("çalıştırılmamalı"))


if __name__ == "__main__":
    unittest.main()
