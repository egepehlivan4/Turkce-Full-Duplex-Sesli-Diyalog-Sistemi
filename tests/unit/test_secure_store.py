"""Şifreli depo: parola -> anahtar (diske yazılmaz), eklemeli kayıtlar,
yarım kalan son kayıt (Ctrl+C), değiştirilmiş kayıt, yanlış parola, .env."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _fakes  # noqa: F401  (yol)
from modules import secure_store as ss

PW = "uzun-bir-parola-123"


class TestVault(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.v = ss.Vault.create(self.root, PW)

    def tearDown(self):
        self.tmp.cleanup()

    def test_key_not_on_disk_and_wrong_password(self):
        meta = json.loads((self.root / ss.VAULT_FILE).read_text(encoding="utf-8"))
        self.assertIn("UNUTULURSA", meta["uyari"])
        disk = b"".join(p.read_bytes() for p in self.root.rglob("*") if p.is_file())
        self.assertNotIn(self.v._key, disk)
        self.assertNotIn(PW.encode(), disk)
        with self.assertRaises(ss.WrongPassword):
            ss.Vault.open(self.root, PW + "x")
        self.assertEqual(ss.Vault.open(self.root, PW)._key, self.v._key)
        with self.assertRaises(ValueError):
            ss.Vault.create(self.root / "b", "kisa")

    def test_lines_roundtrip_and_ciphertext(self):
        p = self.root / "o.jsonl.enc"
        w = self.v.writer(p)
        for i in range(3):
            w.write(json.dumps({"event": "asr_final", "text": f"gizli söz {i}"}, ensure_ascii=False) + "\n")
        w.close()
        self.assertNotIn("gizli".encode(), p.read_bytes())
        events, bad, cut = self.v.read_jsonl(p)
        self.assertEqual(([e["text"] for e in events], bad, cut), (["gizli söz 0", "gizli söz 1", "gizli söz 2"], 0, False))

    def test_truncated_tail_keeps_earlier_records_and_resume(self):
        p = self.root / "o.jsonl.enc"
        w = self.v.writer(p)
        w.write('{"a": 1}\n')
        w.write('{"a": 2}\n')
        w.close()
        with open(p, "r+b") as f:  # son kaydın yarısı (çökme)
            f.truncate(p.stat().st_size - 5)
        events, _, cut = self.v.read_jsonl(p)
        self.assertEqual(([e["a"] for e in events], cut), ([1], True))
        w = self.v.writer(p)  # devam: yarım kayıt atılır, sıra korunur
        w.write('{"a": 3}\n')
        w.close()
        events, _, cut = self.v.read_jsonl(p)
        self.assertEqual(([e["a"] for e in events], cut), ([1, 3], False))

    def test_tamper_detected(self):
        p = self.root / "o.enc"
        w = self.v.writer(p)
        w.write(b"x" * 100)
        w.close()
        data = bytearray(p.read_bytes())
        data[-3] ^= 1
        p.write_bytes(bytes(data))
        # SON kayıttaki değişiklik elektrik kesintisinden ayırt edilemez: kayıt atılır ve
        # dosya "yarım" bildirilir (kesip atmakla aynı güç; sessizce kabul edilmez).
        self.assertEqual(self.v.read_records(p), ([], True))
        w = self.v.writer(p)
        w.write(b"y")
        w.write(b"z")
        w.close()
        data = bytearray(p.read_bytes())
        data[len(ss.MAGIC) + 16 + 4 + 13] ^= 1  # ortadaki kayıt: arkasında sağlam kayıt var
        p.write_bytes(bytes(data))
        with self.assertRaises(ss.CorruptFile):
            self.v.read_records(p)

    def test_atomic_bytes(self):
        p = self.root / "s.wav.enc"
        blob = os.urandom(ss.CHUNK * 2 + 7)
        self.v.write_bytes_atomic(p, blob)
        self.v.write_bytes_atomic(p, blob[:10])
        self.assertEqual(self.v.read_bytes(p), (blob[:10], False))
        self.assertEqual([x.name for x in self.root.iterdir() if x.suffix == ".tmp"], [])

    def test_unlock_env_and_dotenv_refused(self):
        ss._OPEN.clear()
        with mock.patch.dict(os.environ, {ss.PASSWORD_ENV: PW}):
            v = ss.vault_for(self.root / "K01" / "x.jsonl.enc")
        self.assertEqual(v._key, self.v._key)
        ss._OPEN.clear()
        (self.root / ".env").write_text(f"{ss.PASSWORD_ENV}=abc\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, ".env"):
            ss.check_env_file(self.root)
        ss._OPEN.clear()


if __name__ == "__main__":
    unittest.main()
