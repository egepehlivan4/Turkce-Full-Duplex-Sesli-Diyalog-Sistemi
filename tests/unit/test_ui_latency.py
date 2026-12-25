"""Arayüz karar yolunu yavaşlatmaz (sahte donanım, gerçek zamanlı tempo):
aynı karar; ana döngü kuyruk beklemesi arayüz kapalı/takılı/SSE'de < 5 ms;
takılı tarayıcıda olay atılır, döngü beklemez. Ayrıntılı ölçüm:
ui_latency_bench.py (README)."""

import tempfile
import unittest
from pathlib import Path

import ui_latency_bench as bench


class TestUiLatency(unittest.TestCase):
    def test_ui_on_off_same_decision_no_queue_lag(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = {m: bench.run_once(m, Path(tmp)) for m in ("kapali", "takili", "sse")}
        for mode, r in runs.items():
            self.assertEqual(r["decision"], "INTERRUPT", mode)
            self.assertIsNotNone(r["latency_ms"], mode)
            self.assertLess(r["queue_ms"], 5.0, mode)
        self.assertGreater(runs["takili"]["dropped"], 0)  # tarayıcı okumadı: olay atıldı
        self.assertGreater(runs["sse"]["sse_read"], 0)
        self.assertEqual(runs["sse"]["dropped"], 0)


if __name__ == "__main__":
    unittest.main()
