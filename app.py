"""
Yerel web arayüzü: tarayıcıda canlı diyalog, kayıtlı oturumlar ve yöntem
karşılaştırması. Mikrofon, hoparlör ve modeller Python'da kalır; tarayıcı
yalnızca gösterir ve komut gönderir (yalnızca 127.0.0.1).

Çalıştırma:
    python app.py                          # canlı (kulaklık takılı)
    python app.py --oynat 20261225_225220  # yedek sunum: kayıttan, mikrofon/Ollama/model yok
    python app.py --tarayici-acma --port 8800
"""

import argparse
import sys
import webbrowser

from ui.events import EventBus
from ui.server import UiServer

DEFAULT_PORT = 8765


def build_app(args, bus):
    if args.oynat:  # mikrofon/Ollama/model modülleri hiç içe aktarılmaz
        from ui.playback import PlaybackApp

        return PlaybackApp(bus, args.oynat, speed=args.hiz)
    from ui.live import LiveApp

    return LiveApp(bus)


def start_server(app, bus, port: int) -> UiServer:
    try:
        return UiServer(app, port, bus)
    except OSError:  # port dolu: boş bir port
        return UiServer(app, 0, bus)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Türkçe tam çift yönlü sesli diyalog: yerel web arayüzü")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--oynat", metavar="OTURUM", default=None,
                    help="yedek sunum: kayıtlı oturumu canlıymış gibi akıt (mikrofon, Ollama, model gerekmez)")
    ap.add_argument("--hiz", type=float, default=1.0, help="--oynat hızı (1 = gerçek zaman)")
    ap.add_argument("--tarayici-acma", action="store_true", help="tarayıcıyı otomatik açma")
    args = ap.parse_args(argv)

    bus = EventBus()
    app = build_app(args, bus)
    server = start_server(app, bus, args.port)
    print(f"Arayüz: {server.url}  (kapatmak için Ctrl+C)")
    if not args.tarayici_acma:
        webbrowser.open(server.url)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.stopping.set()
        server.server_close()
        app.close()
        print("Arayüz kapandı.", file=sys.stderr)


if __name__ == "__main__":
    main()
