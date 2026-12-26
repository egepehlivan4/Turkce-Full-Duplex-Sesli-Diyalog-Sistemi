"""Bulut ikinci kontrol: ses ve kişisel bilgi gitmez, varsayılan kapalı + kuru çalıştırma,
maliyet tahmini, anlaşmazlıklar öncelikli inceleme listesinde. Ağa çıkılmaz."""

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _fakes  # noqa: F401
from data_pipeline import cloud_check as cc
from data_pipeline import steps, synthetic
from data_pipeline.common import read_json, write_json
from data_pipeline.redact import redact
from data_pipeline.sources import load_sources

PII = ["Ahmet", "0532 123 45 67", "zeynep.kaya@ornek.com", "Atatürk Mahallesi", "Gül Sokak", "No: 12"]


class TestRedact(unittest.TestCase):
    def test_identifiers_removed(self):
        cases = {
            "Ahmet Bey dün aradı, numarası 0532 123 45 67.": "[AD] dün aradı, numarası [TELEFON].",
            "Bana zeynep.kaya@ornek.com adresine yazın.": "Bana [E-POSTA] adresine yazın.",
            "Atatürk Mahallesi Gül Sokak No: 12 Daire 3 adresindeyim.": "[ADRES] adresindeyim.",
            "Dün Ayşe ile konuştuk.": "Dün [AD] ile konuştuk.",
            "Mehmet geldi mi?": "[AD] geldi mi?",
            "Dr. Selin Yılmaz bakacak.": "[AD] [AD] bakacak.",
            "Kemal'in kliniği +90 212 555 12 34.": "[AD] kliniği [TELEFON].",
            # konuşma dökümü biçimleri
            "beni sıfır beş yüz otuz iki yüz on bir yirmi iki otuz üç ara": "beni [TELEFON] ara",
            "mailim ahmet nokta yilmaz at gmail nokta com": "mailim [E-POSTA]",
            "ahmet yılmaz ile konuştum": "[AD] yılmaz ile konuştum",
        }
        for raw, want in cases.items():
            self.assertEqual(redact(raw), want, raw)

    def test_plain_text_kept_and_names_list(self):
        self.assertEqual(redact("Randevunuz yarın saat onda. Hangi gün uygun?"), "Randevunuz yarın saat onda. Hangi gün uygun?")
        self.assertEqual(redact("Tuncay geldi.", names=["tuncay"]), "[AD] geldi.")


class TestCloud(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        synthetic.write_dataset_dir(self.root, n_sources=1, n_events=6)
        (self.src,), _ = load_sources(self.root)
        steps.prepare(self.root, self.src)
        steps.diarize(self.root, self.src, "fake")
        steps.candidates(self.root, self.src)
        steps.transcribe(self.root, self.src, "fake")
        steps.autolabel(self.root, self.src)
        # metne kişisel bilgi ekle (ana konuşmacının sözlerine)
        p = steps.paths(self.root, "yapay_00")["trans"]
        tr = read_json(p)
        c1 = read_json(steps.paths(self.root, "yapay_00")["cands"])["candidates"][0]
        extra = " ".join(PII).split()
        t0 = c1["onset_s"] - 0.1 - 0.01 * len(extra)
        tr["words"] += [{"start": t0 + 0.01 * i, "end": t0 + 0.01 * i + 0.005, "word": w} for i, w in enumerate(extra)]
        tr["words"].sort(key=lambda w: w["start"])
        write_json(p, tr)

    def tearDown(self):
        self._tmp.cleanup()

    def test_dry_run_default_writes_file_and_never_calls_provider(self):
        prov = cc.FakeProvider()
        r = cc.run(self.root, [self.src], "r1", provider_obj=prov, enabled=True)  # açık olsa da --send yok
        self.assertFalse(r["sent"])
        self.assertEqual(prov.seen, [])
        lines = (r["dir"] / "requests.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), r["estimate"]["requests"])
        self.assertGreater(len(lines), 0)
        self.assertFalse((r["dir"] / "responses.jsonl").exists())
        for line in lines:
            req = json.loads(line)
            self.assertEqual(set(req), {"id", "before", "listener", "after", "overlap_mixed", "timing"})  # ses / etiket yok
            self.assertNotIn("[AD]:", req["before"] + req["after"])  # konuşmacı etiketleri bozulmaz
            self.assertEqual(set(req["timing"]), {"overlap_ms", "listener_ms", "kind"})
            for v in (req["before"], req["listener"], req["after"]):
                self.assertIsInstance(v, str)
        blob = "\n".join(lines)
        for pii in PII:
            self.assertNotIn(pii, blob)
        self.assertIn("[TELEFON]", blob)
        self.assertNotIn("backchannel\"", blob.replace('"label"', ""))  # otomatik etiket gitmez

    def test_send_requires_enabled_and_provider(self):
        with self.assertRaisesRegex(RuntimeError, "kapalı"):
            cc.run(self.root, [self.src], "r2", send=True, provider="fake", enabled=False)
        with self.assertRaisesRegex(RuntimeError, "sağlayıcı yok"):
            cc.run(self.root, [self.src], "r2", send=True, provider="gercek", enabled=True)
        from config import SETTINGS
        self.assertFalse(SETTINGS.cloud_check_enabled)  # varsayılan kapalı

    def test_estimate_and_disagreements_first(self):
        cfg = dataclasses.replace(cc.SETTINGS, cloud_price_in_per_m=2.0, cloud_price_out_per_m=8.0)
        with mock.patch.object(cc, "SETTINGS", cfg):
            r = cc.run(self.root, [self.src], "r3", send=True, provider_obj=cc.FakeProvider(lambda q: "interruption"),
                       enabled=True)
        e = r["estimate"]
        self.assertTrue(r["sent"])
        self.assertAlmostEqual(e["cost_est"], round(e["input_tokens_est"] / 1e6 * 2 + e["output_tokens_est"] / 1e6 * 8, 4))
        out = cc.compare(self.root, [self.src], "r3")
        rows = [l.split(",") for l in out["path"].read_text(encoding="utf-8").splitlines()]
        header, rows = rows[0], rows[1:]
        dis = [r[header.index("disagree")] for r in rows]
        self.assertEqual(dis, sorted(dis, reverse=True))  # anlaşmazlıklar önce
        self.assertGreater(out["disagree"], 0)
        self.assertEqual(set(header), {"source_id", "cand_id", "onset_s", "auto_label", "cloud_label", "disagree",
                                       "suspicious", "priority"})  # liste metin içermez

    def test_no_network_libraries(self):
        text = Path(cc.__file__).read_text(encoding="utf-8")
        for banned in ("requests", "urllib", "http.client", "socket", "anthropic", "openai"):
            self.assertNotIn(f"import {banned}", text)


if __name__ == "__main__":
    unittest.main()
