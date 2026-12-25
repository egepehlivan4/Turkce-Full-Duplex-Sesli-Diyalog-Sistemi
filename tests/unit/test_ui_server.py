"""Arayüz sunucusu: güvenlik (127.0.0.1, Host, anahtar, Origin), statik
dosyalar, JSON (NaN), SSE (geçmiş + canlı + atılan olay bildirimi), Range."""

import http.client
import json
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path

from ui.events import EventBus
from ui.server import UiServer, clean_json


class FakeApp:
    def __init__(self, wav=None):
        self.get_routes = {"/api/durum": lambda q: {"mod": "test", "nan": float("nan"), "q": q}}
        self.posted = []
        self.post_routes = {"/api/komut": lambda body: self.posted.append(body) or {"tamam": True}}
        self.wav = wav

    def clock(self):
        return 1.5

    def audio_path(self, session):
        return self.wav if session == "s1" else None


class _ServerCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.wav = Path(self.tmp.name) / "s1.wav"
        self.wav.write_bytes(bytes(range(256)) * 4)
        self.bus = EventBus(maxsize=5)
        self.app = FakeApp(self.wav)
        self.server = UiServer(self.app, 0, self.bus)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.host = f"127.0.0.1:{self.server.port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def request(self, method, path, headers=None, body=None, host=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=5)
        h = {"Host": host or self.host, **(headers or {})}
        conn.request(method, path, body=body, headers=h)
        r = conn.getresponse()
        data = r.read()
        conn.close()
        return r, data

    def key(self):
        return {"X-Anahtar": self.server.token}


class TestSecurity(_ServerCase):
    def test_binds_loopback_only(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_index_embeds_token_and_rejects_foreign_host(self):
        r, body = self.request("GET", "/")
        self.assertEqual(r.status, 200)
        self.assertIn(self.server.token.encode(), body)
        self.assertIn("default-src 'self'", r.getheader("Content-Security-Policy"))
        r, _ = self.request("GET", "/", host="evil.example:80")
        self.assertEqual(r.status, 403)  # DNS rebinding
        r, _ = self.request("GET", "/", host=f"localhost:{self.server.port}")
        self.assertEqual(r.status, 200)

    def test_api_requires_token(self):
        r, _ = self.request("GET", "/api/durum")
        self.assertEqual(r.status, 403)
        r, _ = self.request("GET", "/api/durum", {"X-Anahtar": "yanlis"})
        self.assertEqual(r.status, 403)
        r, body = self.request("GET", "/api/durum?x=1", self.key())
        self.assertEqual(r.status, 200)
        data = json.loads(body)
        self.assertEqual(data, {"mod": "test", "nan": None, "q": {"x": "1"}})  # NaN -> null
        r, _ = self.request("GET", f"/api/durum?anahtar={self.server.token}")
        self.assertEqual(r.status, 200)

    def test_post_requires_same_origin(self):
        body = json.dumps({"yontem": "context"})
        r, _ = self.request("POST", "/api/komut", self.key(), body)
        self.assertEqual(r.status, 403)  # Origin yok
        r, _ = self.request("POST", "/api/komut", {**self.key(), "Origin": "http://evil.example"}, body)
        self.assertEqual(r.status, 403)
        r, _ = self.request("POST", "/api/komut", {"Origin": f"http://{self.host}"}, body)
        self.assertEqual(r.status, 403)  # anahtar yok
        r, data = self.request("POST", "/api/komut", {**self.key(), "Origin": f"http://{self.host}",
                                                     "Content-Type": "application/json"}, body)
        self.assertEqual((r.status, json.loads(data)), (200, {"tamam": True}))
        self.assertEqual(self.app.posted, [{"yontem": "context"}])
        r, _ = self.request("POST", "/api/komut", {**self.key(), "Origin": f"http://{self.host}"}, "[1]")
        self.assertEqual(r.status, 400)

    def test_static_no_traversal(self):
        for path in ("/static/../server.py", "/static/%2e%2e/server.py", "/static/app.py", "/etc/passwd"):
            r, _ = self.request("GET", path)
            self.assertEqual(r.status, 404, path)
        r, body = self.request("GET", "/static/app.css")
        self.assertEqual((r.status, r.getheader("Content-Type")), (200, "text/css; charset=utf-8"))
        r, body = self.request("GET", "/static/fonts/archivo-latin.woff2")
        self.assertEqual((r.status, r.getheader("Content-Type"), body[:4]), (200, "font/woff2", b"wOF2"))
        r, body = self.request("GET", "/static/fonts/OFL.txt")
        self.assertEqual(r.status, 200)
        self.assertIn(b"SIL Open Font License", body)


class TestAudioRange(_ServerCase):
    def test_range_and_missing(self):
        r, body = self.request("GET", "/api/ses?oturum=s1", {**self.key(), "Range": "bytes=10-19"})
        self.assertEqual((r.status, body, r.getheader("Content-Range")), (206, bytes(range(10, 20)), "bytes 10-19/1024"))
        r, body = self.request("GET", "/api/ses?oturum=s1", self.key())
        self.assertEqual((r.status, len(body), r.getheader("Accept-Ranges")), (200, 1024, "bytes"))
        r, _ = self.request("GET", "/api/ses?oturum=s1", {**self.key(), "Range": "bytes=5000-"})
        self.assertEqual(r.status, 416)
        r, _ = self.request("GET", "/api/ses?oturum=yok", self.key())
        self.assertEqual(r.status, 404)


class TestSse(_ServerCase):
    def test_history_then_live_and_clock(self):
        self.bus.publish({"event": "eski", "elapsed_s": 0.1})
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=5)
        conn.request("GET", f"/api/olaylar?anahtar={self.server.token}", headers={"Host": self.host})
        r = conn.getresponse()
        self.assertEqual(r.getheader("Content-Type"), "text/event-stream; charset=utf-8")
        deadline = time.time() + 2
        while self.bus.subscriber_count == 0 and time.time() < deadline:
            time.sleep(0.01)
        self.bus.publish({"event": "yeni", "x": float("inf")})
        events, clock = [], None
        while len(events) < 2 or clock is None:
            line = r.fp.readline().decode().strip()
            if line.startswith("data: "):
                payload = json.loads(line[6:])
                if "t" in payload and len(payload) == 1:
                    clock = payload["t"]
                else:
                    events.append(payload)
        conn.close()
        self.assertEqual([e["event"] for e in events], ["eski", "yeni"])
        self.assertIsNone(events[1]["x"])
        self.assertEqual(clock, 1.5)


class TestEventBus(unittest.TestCase):
    def test_publish_never_blocks_and_counts_drops(self):
        bus = EventBus(maxsize=3, history=10)
        slow, _ = bus.subscribe()  # hiç okumayan tarayıcı
        t0 = time.perf_counter()
        for i in range(10000):
            bus.publish({"event": "e", "i": i})
        per_call_us = (time.perf_counter() - t0) / 10000 * 1e6
        self.assertEqual(slow.dropped, 10000 - 3)
        self.assertEqual([slow.queue.get_nowait()[1]["i"] for _ in range(3)], [0, 1, 2])
        self.assertRaises(queue.Empty, slow.queue.get_nowait)
        self.assertLess(per_call_us, 200)  # yayıncı beklemez (ölçülen genelde birkaç µs)
        _, history = bus.subscribe()
        self.assertEqual(len(history), 10)  # sınırlı geçmiş
        bus.reset()
        _, history = bus.subscribe()
        self.assertEqual([r["event"] for _, r in history], ["ui_reset"])
        bus.unsubscribe(slow)
        self.assertEqual(bus.subscriber_count, 2)

    def test_clean_json(self):
        self.assertEqual(clean_json({"a": [float("nan"), 1.0, {"b": float("-inf")}]}), {"a": [None, 1.0, {"b": None}]})


if __name__ == "__main__":
    unittest.main()
