"""app.py --deney: kasa oluşturma (parola iki kez + ANLADIM), açma, yanlış parola."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _fakes  # noqa: F401
import app
from modules import secure_store as ss


class TestOpenVault(unittest.TestCase):
    def test_create_requires_confirmation_then_open(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ss.PASSWORD_ENV, None)
            root = Path(tmp) / "deney"
            with mock.patch("builtins.print"):
                with self.assertRaises(SystemExit):
                    app.open_vault(root, ask=lambda _: "uzun-parola-1234", confirm=lambda _: "evet")
                self.assertFalse(ss.Vault.exists(root))
                with self.assertRaises(SystemExit):
                    answers = iter(["uzun-parola-1234", "baska-parola-12"])
                    app.open_vault(root, ask=lambda _: next(answers), confirm=lambda _: "ANLADIM")
                v = app.open_vault(root, ask=lambda _: "uzun-parola-1234", confirm=lambda _: "ANLADIM")
                self.assertTrue(ss.Vault.exists(root))
                self.assertEqual(app.open_vault(root, ask=lambda _: "uzun-parola-1234")._key, v._key)
                with self.assertRaises(SystemExit):
                    app.open_vault(root, ask=lambda _: "yanlis-parola-00")


if __name__ == "__main__":
    unittest.main()
