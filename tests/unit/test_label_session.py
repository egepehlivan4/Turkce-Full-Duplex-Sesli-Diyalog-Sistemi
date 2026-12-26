"""tools/label_session.py: kör etiketleme, kaldığı yerden devam, geri al
(ses çalma sahte; modelsiz)."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import label_session as ls  # noqa: E402
from test_replay import MIC0, SR, _assistant, _decision, _live_vad_events, _mic, _start, _write_session  # noqa: E402


def _session(tmp: Path) -> Path:
    """Üç kullanıcı sesi: biri asistandan önce (LISTEN), ikisi asistan konuşurken."""
    mic = _mic(9000, [(200, 700), (2000, 2400), (5000, 6200)])
    vad_events = _live_vad_events(mic)
    events = [_start()] + vad_events + _assistant(MIC0 + 1.4, MIC0 + 8.5, MIC0 + 1.5, 7000)
    events += [_decision(2, "IGNORE", "window", 400.0), _decision(3, "INTERRUPT", "window", 704.0)]
    return _write_session(tmp, "lab", mic, events)


class _Player:
    def __init__(self):
        self.clips = []

    def __call__(self, audio, sr):
        self.clips.append(audio.copy())


class TestLabelSession(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.stem = _session(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def run_labels(self, answers, **kwargs):
        answers = list(answers)
        player = _Player()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            path = ls.run_labeling(
                self.stem, "ege", self.tmp / "labels", ask=lambda prompt: answers.pop(0), play=player, **kwargs
            )
        return path, out.getvalue(), player

    def test_only_speak_onsets_and_no_decision_shown(self):
        path, out, player = self.run_labels(["b", "s"])
        rows = ls.read_labels(path)
        self.assertEqual(path.name, "lab_ege.csv")
        self.assertEqual([(int(r["utt"]), r["label"]) for r in rows], [(2, "backchannel"), (3, "interruption")])
        self.assertEqual(len(player.clips), 2)
        for word in ("IGNORE", "INTERRUPT", "karar", "decision", "voiced"):
            self.assertNotIn(word, out)

    def test_uppercase_marks_suspicious(self):
        path, _, _ = self.run_labels(["B", "s"])  # büyük harf: emin değilim
        rows = ls.read_labels(path)
        self.assertEqual([(r["label"], r["suspicious"]) for r in rows], [("backchannel", "1"), ("interruption", "")])

    def test_resume_and_undo(self):
        path, _, _ = self.run_labels(["d", "g", "x", "q"])  # diğer -> geri al -> belirsiz -> çık
        self.assertEqual([r["label"] for r in ls.read_labels(path)], ["unclear"])
        path, out, player = self.run_labels(["r", "b"])  # yalnızca ikinci örnek sorulur; r tekrar çalar
        rows = ls.read_labels(path)
        self.assertEqual([(int(r["utt"]), r["label"]) for r in rows], [(2, "unclear"), (3, "backchannel")])
        self.assertEqual(len(player.clips), 2)
        self.assertIn("1 etiketli", out)

    def test_clip_window_and_right_channel_muted_after_onset(self):
        stereo = np.full((10 * SR, 2), 1000, dtype=np.int16)
        onset = 5 * SR
        muted = ls.clip(stereo, SR, onset)
        self.assertEqual(len(muted), 5 * SR)  # 3 sn önce + 2 sn sonra
        self.assertTrue((muted[3 * SR :, 1] == 0).all())
        self.assertTrue((muted[: 3 * SR - 200, 1] > 0).all())
        self.assertTrue((muted[:, 0] > 0).all())  # mikrofon kanalı hep çalar
        full = ls.clip(stereo, SR, onset, full_right=True)
        self.assertTrue((full[:, 1] > 0).all())

    def test_clip_is_aligned_with_onset(self):
        """Çalınan parçadaki 3. saniye, onset'teki mikrofon örneğidir."""
        _, _, player = self.run_labels(["b", "b"])
        first = player.clips[0]
        self.assertGreater(abs(first[3 * SR + 800, 0]), 0.2)  # onset (1984 ms penceresi) + 50 ms: ses var
        self.assertLess(abs(first[3 * SR - 400, 0]), 0.01)

    def test_invalid_labeler_name(self):
        with self.assertRaises(ValueError):
            ls.label_path(self.tmp, "lab", "../x")


if __name__ == "__main__":
    unittest.main()
