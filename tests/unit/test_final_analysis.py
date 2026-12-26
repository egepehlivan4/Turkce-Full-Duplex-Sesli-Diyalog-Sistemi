"""final_analysis: H1 (kesin McNemar), H2 (Wilcoxon, geri bildirimsiz katılımcı
hariç), bootstrap (sabit seed), PR alanı, yetersiz veri, hedef kontrolü, hata
dökümü (katılımcı metni şifreli), YAPAY VERİ işareti. Satırlar elle kurulur
(donanım, whisper, torch yok)."""

import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path

import _fakes

sys.path.insert(0, str(_fakes.REPO_ROOT / "tools"))
import final_analysis as fa  # noqa: E402
from modules import secure_store as ss  # noqa: E402


def live_row(kod, method, label, decision, utt, latency=400.0):
    return {"method": method, "session": f"{kod}-{'A' if method == 'Y1' else 'B'}-20990101_000000", "source": kod,
            "utt": utt, "label": label, "decision": decision, "latency_ms": latency, "voiced_ms": 350.0,
            "first_word": "hı", "text_at_decision": "hı hı", "text_final": "hı hı", "ctx_prev": "",
            "ctx_current": "Randevunuz", "ms_since_sentence_start": 900.0}


def person(kod, a=True, b=True):
    return {"kod": kod, "mod": "katilimci", "etik": "", "eksik": 0,
            "oturumlar": {"A": "x" if a else None, "B": "y" if b else None}}


def offline_row(session, method, label, decision, utt, w=750, p=0.5):
    return {"method": method, "session": session, "source": fa.source_of(session), "utt": utt, "window_ms": w,
            "label": label, "decision": decision, "pred_class": label, "p_interruption": p, "latency_ms": w + 0.1}


def study(n_people=7, y5_fs=0):
    """Her katılımcı: Y1'de 4 geri bildirimin hepsi keser, Y5'te y5_fs tanesi; 2 söz kesme yakalanır."""
    live, people = [], []
    for i in range(n_people):
        kod = f"K{i + 1:02d}"
        people.append(person(kod))
        for u in range(4):
            live.append(live_row(kod, "Y1", "backchannel", "INTERRUPT", u))
            live.append(live_row(kod, "Y5", "backchannel", "INTERRUPT" if u < y5_fs else "IGNORE", u, latency=700.0))
        for u in (10, 11):
            live.append(live_row(kod, "Y1", "interruption", "INTERRUPT", u))
            live.append(live_row(kod, "Y5", "interruption", "INTERRUPT", u, latency=700.0))
    return live, people


class TestStats(unittest.TestCase):
    def test_average_precision(self):
        ap, rec, prec = fa.average_precision([0.9, 0.8, 0.7, 0.1], [True, False, True, False])
        self.assertAlmostEqual(ap, 0.5 * 1.0 + 0.5 * (2 / 3))
        self.assertEqual(rec[-1], 1.0)
        self.assertEqual(fa.average_precision([0.3, 0.2], [False, False])[0], None)
        self.assertAlmostEqual(fa.average_precision([0.5, 0.5], [True, False])[0], 0.5)  # eşit skor tek eşik

    def test_bootstrap_fixed_seed(self):
        clusters = {k: [k_i] for k, k_i in zip("abcdef", [0.1, 0.4, 0.3, 0.9, 0.2, 0.5])}
        stat = lambda s: sum(s) / len(s)  # noqa: E731
        self.assertEqual(fa.bootstrap(clusters, stat, 500, 0), fa.bootstrap(clusters, stat, 500, 0))
        self.assertEqual(fa.bootstrap({"a": [1.0]}, stat, 100, 0), (None, None, 0))

    def test_h1_mcnemar_and_insufficient(self):
        rows = []
        for i in range(12):  # 12 geri bildirim: Y3 hepsinde keser, Y5 yalnız 2'sinde
            s = f"K{i % 4 + 1:02d}-A-20990101_000000"
            rows.append(offline_row(s, "Y3", "backchannel", "INTERRUPT", i))
            rows.append(offline_row(s, "Y5", "backchannel", "INTERRUPT" if i < 2 else "IGNORE", i))
        r = fa.h1(rows, 750, 300, 0)
        self.assertEqual((r["n_pairs"], r["b_y3_only"], r["c_y5_only"], r["status"]), (12, 10, 0, "ok"))
        self.assertAlmostEqual(r["p_mcnemar"], 2 / 2**10)
        self.assertEqual(r["n_sources"], 4)
        self.assertAlmostEqual(r["diff"], 10 / 12)
        small = fa.h1(rows[:8], 750, 300, 0)  # 4 çift -> yetersiz
        self.assertEqual(small["status"], "yetersiz veri")
        self.assertIn("yetersiz veri", fa._p(small["p_mcnemar"], small["status"]))

    def test_h2_excludes_participants_without_backchannel(self):
        live, people = study(7, y5_fs=1)
        live = [r for r in live if not (r["source"] == "K07" and r["method"] == "Y5" and r["label"] == "backchannel")]
        people.append(person("K08", b=False))
        r = fa.h2(live, people, 300, 0)
        self.assertEqual(r["n"], 6)
        self.assertEqual({e["kod"] for e in r["excluded"]}, {"K07", "K08"})
        self.assertIn("Y5", next(e["neden"] for e in r["excluded"] if e["kod"] == "K07"))
        self.assertEqual(r["status"], "ok")
        self.assertLess(r["p_wilcoxon"], 0.05)  # 6 katılımcının hepsinde Y5 daha az susuyor
        self.assertAlmostEqual(r["mean_diff"], 0.75)
        r5 = fa.h2(*study(5), 300, 0)
        self.assertEqual((r5["status"], r5["p_wilcoxon"]), ("yetersiz veri", None))

    def test_target_check(self):
        t = fa.target_check(study(7, y5_fs=1)[0])
        self.assertAlmostEqual(t["reduction"], 0.75)
        self.assertEqual((t["reduction_status"], t["catch_status"]), ("sağlandı", "sağlandı"))
        t2 = fa.target_check(study(1)[0])
        self.assertEqual(t2["reduction_status"], "yetersiz veri")

    def test_errors_and_latency(self):
        live, people = study(7, y5_fs=1)
        live.append(live_row("K01", "Y5", "interruption", "IGNORE", 12))
        errs = fa.error_rows(live, [], 750)
        self.assertEqual(sum(e["hata"] == "kacirilan_soz_kesme" for e in errs), 1)
        self.assertEqual(sum(e["yontem"] == "Y5" and e["hata"] == "yanlis_susma" for e in errs), 7)
        table = {r["yontem"]: r for r in fa.method_table(live, "canlı")}
        self.assertEqual(table["Y5"]["gecikme_medyan_ms"], 700.0)
        self.assertEqual(table["Y1"]["yanlis_susma_gb"], 1.0)


class TestParticipants(unittest.TestCase):
    def test_planned_methods_and_incomplete(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "K01"
            d.mkdir()
            steps = {"A": {"durum": "tamam", "denemeler": [{"oturum": "K01-A-1", "durum": "eksik"},
                                                          {"oturum": "K01-A-2", "durum": "tamam"}]},
                     "B": {"durum": "atlandi", "denemeler": [{"oturum": "K01-B-1", "durum": "eksik"}]}}
            (d / "durum.json").write_text(json.dumps({"kod": "K01", "mod": "katilimci", "sira": ["context", "vad_only"],
                                                      "adimlar": steps}), encoding="utf-8")
            (p,) = fa.participants(Path(tmp))
        self.assertEqual(p["oturumlar"], {"A": "K01-A-2", "B": None})
        self.assertEqual(p["yontemler"], {"A": "context", "B": "vad_only"})
        self.assertEqual(p["eksik"], 2)
        self.assertEqual(fa.participants(Path(tmp) / "yok"), [])


class TestOutputs(unittest.TestCase):
    def test_outputs_encrypted_dump_and_synthetic_marks(self):
        live, people = study(7, y5_fs=1)
        offline = [offline_row("20261225_120347", m, lab, d, u, p=p)
                   for u, (m, lab, d, p) in enumerate([("Y3", "backchannel", "INTERRUPT", 0.8), ("Y5", "backchannel", "IGNORE", 0.2),
                                                       ("Y3", "interruption", "INTERRUPT", 0.9), ("Y5", "interruption", "INTERRUPT", 0.9)])]
        labels = {("K01-A-20990101_000000", 0): {"yapay": "backchannel"}}
        synthetic = fa.is_synthetic(False, labels, people, {})
        self.assertTrue(synthetic)
        res = fa.analyze(live, people, offline, labels, n_boot=200, synthetic=synthetic, model_dir="m")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "deney"
            vault = ss.Vault.create(root, "yapay-test-parolasi")
            out = Path(tmp) / "analiz"
            with self.assertRaises(RuntimeError):
                fa.write_outputs(res, live, offline, out, vault=None)
            written = fa.write_outputs(res, live, offline, out, vault=vault)
            names = {p.name for p in written}
            self.assertIn("hata_dokumu.csv.enc", names)
            self.assertNotIn("hata_dokumu.csv", names)
            for png in ("canli_oranlar.png", "h2_katilimci.png", "pr_egrisi.png", "gecikme.png", "cevrimdisi_oranlar.png"):
                self.assertTrue((out / png).read_bytes().startswith(b"\x89PNG"), png)
            md = (out / "ozet.md").read_text(encoding="utf-8")
            self.assertTrue(md.startswith(f"> **{fa.SYNTH_BANNER}**"))
            for name in ("yontemler.csv", "hipotezler.csv", "h2_katilimci.csv", "hata_ozeti.csv", "hedef.csv"):
                rows = list(csv.DictReader(open(out / name, encoding="utf-8")))
                self.assertTrue(all(r["yapay_veri"] == "EVET" for r in rows), name)
            for path in out.iterdir():  # katılımcı metni şifresiz dosyalarda yok
                if path.suffix != ".enc" and path.suffix != ".png":
                    self.assertNotIn("Randevunuz", path.read_text(encoding="utf-8"), path.name)
            data, _ = vault.read_bytes(out / "hata_dokumu.csv.enc")
            dump = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
            self.assertEqual(dump[0]["baglam_cumle"], "Randevunuz")
            self.assertEqual(dump[0]["yapay_veri"], "EVET")


if __name__ == "__main__":
    unittest.main()
