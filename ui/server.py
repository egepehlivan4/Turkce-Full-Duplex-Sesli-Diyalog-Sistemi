"""Yerel HTTP sunucusu: statik sayfa, JSON API, SSE olay akışı.

Güvenlik (yalnızca bu bilgisayar):
- Yalnızca 127.0.0.1'e bağlanır.
- Host başlığı 127.0.0.1:<port> ya da localhost:<port> olmalı (DNS rebinding).
- /api/* için oturum anahtarı: X-Anahtar başlığı ya da ?anahtar= (EventSource
  başlık gönderemez). Anahtar her açılışta rastgele, sayfaya gömülür.
- Komutlar (POST) için Origin başlığı bu sunucunun kendisi olmalı.
"""

import hmac
import json
import math
import mimetypes
import os
import queue
import secrets
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml",
                ".woff2": "font/woff2", ".txt": "text/plain; charset=utf-8"}  # yazı tipi + lisansı (ui/static/fonts)
MAX_BODY = 64 * 1024
SSE_KEEPALIVE_S = 0.5


def clean_json(obj):
    """NaN/inf -> None (JSON'da NaN yok; tarayıcı ayrıştıramaz)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    return obj


def to_json(obj) -> bytes:
    return json.dumps(clean_json(obj), ensure_ascii=False, allow_nan=False).encode("utf-8")


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class UiServer(ThreadingHTTPServer):
    daemon_threads = True
    # POSIX: yeniden açılışta TIME_WAIT'teki porta bağlanabilsin (iki dinleyiciye izin vermez).
    # Windows'ta SO_REUSEADDR başka bir sürecin aynı porta bağlanmasına izin verir: kapalı.
    allow_reuse_address = os.name != "nt"

    def __init__(self, app, port: int = 8765, bus=None):
        """app: get_routes / post_routes sözlükleri ({yol: fonksiyon(sorgu
        ya da gövde)}), isteğe bağlı clock() (oturum saati, sn) ve
        audio_path(oturum)."""
        super().__init__(("127.0.0.1", port), Handler)
        self.app = app
        self.bus = bus
        self.token = secrets.token_urlsafe(24)
        self.port = self.server_address[1]
        self.stopping = threading.Event()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    @property
    def allowed_hosts(self) -> set:
        return {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    def handle_error(self, request, client_address) -> None:
        """Sekme kapanınca/yenilenince kopan bağlantı hata değildir; terminali doldurmasın."""
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)

    def shutdown(self) -> None:
        self.stopping.set()
        super().shutdown()


class Handler(BaseHTTPRequestHandler):
    server: UiServer
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # sessiz (konsol sunum sırasında temiz kalsın)
        pass

    # --- yanıt yardımcıları -------------------------------------------------

    def _send(self, status: int, body: bytes, content_type: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; media-src 'self'; style-src 'self'; script-src 'self'; "
                         "connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
        self.send_header("X-Frame-Options", "DENY")  # başka site çerçeveye alıp tıklatamasın
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, obj) -> None:
        self._send(status, to_json(obj), "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"hata": message})

    # --- denetimler -----------------------------------------------------------

    def _host_ok(self) -> bool:
        return self.headers.get("Host", "") in self.server.allowed_hosts

    def _token_ok(self, query: dict) -> bool:
        given = self.headers.get("X-Anahtar") or (query.get("anahtar") or [""])[0]
        return hmac.compare_digest(given.encode(), self.server.token.encode())

    def _origin_ok(self) -> bool:
        origin = self.headers.get("Origin")
        return origin is not None and origin in {f"http://{h}" for h in self.server.allowed_hosts}

    # --- yönlendirme ----------------------------------------------------------

    def do_GET(self):
        self._handle("GET")

    def do_HEAD(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def _handle(self, method: str) -> None:
        try:
            if not self._host_ok():
                return self._error(403, "izin verilmeyen Host")
            url = urlparse(self.path)
            query = parse_qs(url.query)
            path = url.path
            if not path.startswith("/api/"):
                if method != "GET":
                    return self._error(405, "yöntem yok")
                return self._static(path)
            if not self._token_ok(query):
                return self._error(403, "oturum anahtarı geçersiz")
            if method == "POST":
                if not self._origin_ok():
                    return self._error(403, "izin verilmeyen Origin")
                return self._post(path)
            if path == "/api/olaylar":
                return self._sse()
            if path == "/api/ses":
                return self._audio(query)
            route = self.server.app.get_routes.get(path)
            if route is None:
                return self._error(404, "bulunamadı")
            return self._json(200, route({k: v[0] for k, v in query.items() if k != "anahtar"}))
        except ApiError as exc:
            self._error(exc.status, str(exc))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # tarayıcı bağlantıyı kapattı
        except Exception as exc:  # sunucu çökmesin; hata açıkça döner ve yazılır
            print(f"[arayüz] {self.path}: {exc!r}", file=sys.stderr)
            try:
                self._error(500, f"iç hata: {exc}")
            except OSError:
                pass

    def _post(self, path: str) -> None:
        route = self.server.app.post_routes.get(path)
        if route is None:
            return self._error(404, "bulunamadı")
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            return self._error(413, "istek çok büyük")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            return self._error(400, "geçersiz JSON")
        if not isinstance(body, dict):
            return self._error(400, "gövde bir nesne olmalı")
        self._json(200, route(body))

    def _static(self, path: str) -> None:
        name = "index.html" if path in ("/", "/index.html") else path.removeprefix("/static/")
        if path not in ("/", "/index.html") and not path.startswith("/static/"):
            return self._error(404, "bulunamadı")
        target = (STATIC_DIR / name).resolve()
        if STATIC_DIR not in target.parents or target.suffix not in STATIC_TYPES or not target.is_file():
            return self._error(404, "bulunamadı")
        body = target.read_bytes()
        if target.name == "index.html":
            body = body.replace(b"{{ANAHTAR}}", self.server.token.encode())
        self._send(200, body, STATIC_TYPES[target.suffix])

    def _sse(self) -> None:
        bus = self.server.bus
        if bus is None:
            return self._error(404, "olay akışı yok")
        sub, history = bus.subscribe()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            for seq, record in history:
                self._sse_write(seq, record)
            reported = 0
            clock = getattr(self.server.app, "clock", None)
            while not self.server.stopping.is_set():
                try:
                    seq, record = sub.queue.get(timeout=SSE_KEEPALIVE_S)
                    self._sse_write(seq, record)
                except queue.Empty:
                    pass
                if sub.dropped != reported:  # sayfaya: yetişemediği için atılan olaylar
                    reported = sub.dropped
                    self._sse_write(None, {"event": "ui_dropped", "count": reported})
                now = clock() if clock else None
                self.wfile.write(b"event: saat\ndata: " + to_json({"t": now}) + b"\n\n")
                self.wfile.flush()
        finally:
            bus.unsubscribe(sub)

    def _sse_write(self, seq, record: dict) -> None:
        head = f"id: {seq}\n".encode() if seq is not None else b""
        self.wfile.write(head + b"data: " + to_json(record) + b"\n\n")

    def _audio(self, query: dict) -> None:
        session = (query.get("oturum") or [""])[0]
        finder = getattr(self.server.app, "audio_path", None)
        path = finder(session) if finder else None
        if path is not None:
            return self._send_file(Path(path), mimetypes.guess_type(str(path))[0] or "audio/wav")
        data_of = getattr(self.server.app, "audio_data", None)  # şifreli oturum: bellekte çözülmüş WAV
        data = data_of(session) if data_of else None
        if data is None:
            return self._error(404, "ses kaydı yok")
        self._send_file(None, "audio/wav", data)

    def _send_file(self, path: Path | None, content_type: str, data: bytes | None = None) -> None:
        """Range destekli (tarayıcıda sese atlama için). data verilirse dosya yerine o gönderilir."""
        size = len(data) if data is not None else path.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        status = 200
        if rng and rng.startswith("bytes="):
            a, _, b = rng[6:].split(",")[0].partition("-")
            try:
                if a:
                    start, end = int(a), (int(b) if b else size - 1)
                else:
                    start, end = max(0, size - int(b)), size - 1
            except ValueError:
                return self._error(416, "geçersiz aralık")
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            end = min(end, size - 1)
            status = 206
        if data is not None:
            body = data[start:end + 1]
        else:
            with open(path, "rb") as f:
                f.seek(start)
                body = f.read(end - start + 1)
        extra = {"Accept-Ranges": "bytes"}
        if status == 206:
            extra["Content-Range"] = f"bytes {start}-{end}/{size}"
        self._send(status, body, content_type, extra)
