"""BHR 1. tur (veri hattı) MAJOR düzeltmelerinin testleri."""

import contextlib
import dataclasses
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _fakes  # noqa: F401
import config
from data_pipeline import __main__ as cli
from data_pipeline import autolabel as al
from data_pipeline import cloud_check as cc
from data_pipeline import dataset, share, split, steps, synthetic
from data_pipeline.common import read_csv, read_json, write_csv, write_json
from data_pipeline.sources import load_sources
from test_dp_autolabel_features import C, T


class TestAutolabelText(unittest.TestCase):
    def test_stage_note_is_not_speech(self):
        turns = [T("A", 0, 2.0), T("B", 2.3, 2.7), T("A", 3.0, 5)]
        c = C(2.3, 2.7, kind="pause", main_end=2.0)
        for note in ("[Gülüşmeler]", "(gülme)", "[Müzik]"):
            self.assertEqual(al.label(c, turns, note, 0.9, 0.0)["label"], "other", note)

    def test_overlap_mixed_text_marks_other_unchecked(self):
        r = al.label(C(2.0, 2.4), [T("A", 0, 5), T("B", 2.0, 2.4)], "", 0.9, 0.0, n_mixed=3)
        self.assertEqual((r["label"], r["other_unchecked"]), ("backchannel", True))  # "other" denetlenemedi
        r = al.label(C(2.0, 2.4), [T("A", 0, 5), T("B", 2.0, 2.4)], "hı hı", 0.1, 0.0, n_mixed=3)
        self.assertNotIn("other_unchecked", r)  # dinleyiciye ait metin var

    def test_none_no_speech_prob(self):
        turns = [T("A", 0, 2.0), T("B", 2.3, 2.7), T("A", 3.0, 5)]
        self.assertEqual(al.label(C(2.3, 2.7, kind="pause", main_end=2.0), turns, "", None, 0.0)["label"], "unclear")


class _Pipe(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        synthetic.write_dataset_dir(self.root, n_sources=2, n_events=6)
        self.srcs, _ = load_sources(self.root)
        for s in self.srcs:
            steps.prepare(self.root, s)
            steps.diarize(self.root, s, "fake")
            steps.candidates(self.root, s)
            steps.transcribe(self.root, s, "fake")
            steps.autolabel(self.root, s)

    def tearDown(self):
        self._tmp.cleanup()


class TestPipelineFixes(_Pipe):
    def test_listener_text_excludes_main_speaker_words(self):
        s = self.srcs[0]
        words = [w for w in json.loads(Path(str(s.local_path) + ".words.json").read_text(encoding="utf-8")) if "word" in w]
        main_words = {w["word"] for w in words if w["speaker"] == "A"} - {w["word"] for w in words if w["speaker"] == "B"}
        tr = read_json(steps.paths(self.root, s.source_id)["trans"])
        cands = {c["cand_id"]: c for c in read_json(steps.paths(self.root, s.source_id)["cands"])["candidates"]}
        seen_mixed = False
        for cid, v in tr["candidates"].items():
            li = v["listener"]
            self.assertFalse(set(li["listener_text"].split()) & main_words, li)
            seen_mixed |= cands[int(cid)]["kind"] == "overlap" and li["n_mixed"] > 0
        self.assertTrue(seen_mixed, "örtüşmede karışık kelime hiç sayılmadı")

    def test_features_rerun_when_setting_changes(self):
        s = self.srcs[0]
        steps.features(self.root, s, "fake")
        self.assertEqual(steps.features(self.root, s, "fake"), "atlandı (hazır)")
        changed = dataclasses.replace(config.SETTINGS, barge_in_decision_lead_ms=config.SETTINGS.barge_in_decision_lead_ms + 30)
        with mock.patch.object(config, "SETTINGS", changed):
            self.assertNotEqual(steps.features(self.root, s, "fake"), "atlandı (hazır)")

    def test_stale_manual_labels_refused(self):
        s = self.srcs[0]
        cands = read_json(steps.paths(self.root, s.source_id)["cands"])["candidates"]
        p = self.root / "labels" / f"{s.source_id}_ege.csv"
        rows = [{"session": s.source_id, "utt": c["cand_id"], "onset_ms": c["onset_s"] * 1000, "label": "backchannel",
                 "labeler": "ege", "suspicious": ""} for c in cands]
        write_csv(p, rows, list(rows[0]))
        self.assertEqual(len(dataset.load_labels(self.root, s.source_id, "ege")), len(cands))
        rows[0]["onset_ms"] = rows[0]["onset_ms"] + 500  # adaylar yeniden numaralanmış gibi
        write_csv(p, rows, list(rows[0]))
        with self.assertRaisesRegex(RuntimeError, "eski adaylara"):
            dataset.load_labels(self.root, s.source_id, "ege")

    def test_split_refused_when_candidates_regenerated(self):
        with contextlib.redirect_stdout(io.StringIO()):
            cli.main(["split", "--name", "b1", "--data-dir", str(self.root)])
        plan = read_json(self.root / "splits" / "b1.json")
        sid = next(iter(plan["candidates_fp"]))
        plan["candidates_fp"][sid] = "eski"
        write_json(self.root / "splits" / "b1.json", plan)
        with self.assertRaisesRegex(SystemExit, "eski adaylara"):
            cli.main(["dataset", "--name", "x", "--split", "b1", "--part", "train", "--data-dir", str(self.root)])

    def test_share_allows_url_slug_with_spoken_words(self):
        s = self.srcs[0]
        tr = read_json(steps.paths(self.root, s.source_id)["trans"])
        w = [x["word"] for x in tr["words"]][:3]
        url = "https://example.org/bolum-" + "-".join(w)
        p = self.root / "share" / "u.csv"
        p.parent.mkdir(exist_ok=True)
        p.write_text(f"url,start_s,end_s,label\n{url},1.0,1.5,backchannel\n", encoding="utf-8")
        self.assertEqual(share.validate(p, {url}, share.transcript_bigrams(self.root, self.srcs)), 1)

    def test_audit_lists_kind_by_label(self):
        for s in self.srcs:
            steps.features(self.root, s, "fake")
        r = dataset.build(self.root, self.srcs, "d1")
        md = (r["dir"] / "audit.md").read_text(encoding="utf-8")
        self.assertIn("Aday türü x etiket (seçim etkisi)", md)
        self.assertIn("| pause |", md)
        self.assertIn("| overlap |", md)

    def test_cloud_compare_refuses_renumbered_responses(self):
        r = cc.run(self.root, self.srcs, "r1")
        reqs = [json.loads(l) for l in (r["dir"] / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
        (r["dir"] / "responses.jsonl").write_text("".join(json.dumps({"id": q["id"], "label": "backchannel"}) + "\n"
                                                         for q in reqs), encoding="utf-8")
        cc.compare(self.root, self.srcs, "r1")
        idx = read_json(r["dir"] / "index.json")
        idx[reqs[0]["id"]] += 0.5
        write_json(r["dir"] / "index.json", idx)
        with self.assertRaisesRegex(RuntimeError, "eşleşmiyor"):
            cc.compare(self.root, self.srcs, "r1")


class TestSplitVerify(unittest.TestCase):
    def test_manual_labels_recheck_conditions(self):
        plan = {"test_samples": {f"s{i}": list(range(1, 61)) for i in range(6)}}
        good = {f"s{i}": {u: ("backchannel" if u <= 20 else "interruption" if u <= 40 else "other") for u in range(1, 61)}
                for i in range(6)}
        self.assertEqual(split.verify(plan, good), [])
        bad = {sid: {u: ("unclear" if lab == "interruption" else lab) for u, lab in v.items()} for sid, v in good.items()}
        out = split.verify(plan, bad)
        self.assertTrue(any("interruption" in d for d in out), out)
        missing = {sid: dict(list(v.items())[:30]) for sid, v in good.items()}
        self.assertTrue(any("elle etiketlenmemiş" in d for d in split.verify(plan, missing)))


if __name__ == "__main__":
    unittest.main()
