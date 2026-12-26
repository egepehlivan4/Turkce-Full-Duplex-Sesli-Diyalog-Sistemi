"""
Yerel web arayüzü: tarayıcıda canlı diyalog, kayıtlı oturumlar ve yöntem
karşılaştırması. Mikrofon, hoparlör ve modeller Python'da kalır; tarayıcı
yalnızca gösterir ve komut gönderir (yalnızca 127.0.0.1).

Çalıştırma:
    python app.py                          # canlı (kulaklık takılı)
    python app.py --oynat 20261225_225220  # yedek sunum: kayıttan, mikrofon/Ollama/model yok
    python app.py --tarayici-acma --port 8800
    python app.py --deney                  # deney: katılımcı akışı (kayıtlar şifreli, parola sorulur)
"""

import argparse
import getpass
import sys
import webbrowser

from ui.events import EventBus
from ui.server import UiServer

DEFAULT_PORT = 8765


def open_vault(root, ask=getpass.getpass, confirm=input):
    """Deney kasası: yoksa oluşturur (parola iki kez + 'ANLADIM'), varsa açar.
    Parola diske yazılmaz; SDS_PAROLA ortam değişkeni ya da sorulur."""
    import os

    from config import BASE_DIR
    from modules import secure_store as ss

    ss.check_env_file(BASE_DIR)
    if not ss.Vault.exists(root):
        print("\n" + "!" * 72)
        print(f"  Yeni deney kasası: {root}")
        print(f"  {ss.FORGET_WARNING}")
        print("  Parolayı kayıtlardan AYRI, güvenli bir yerde saklayın (repo, log ve")
        print("  kayıt klasörüne yazmayın).")
        print("!" * 72 + "\n")
        first = ask(f"Yeni parola (en az {ss.MIN_PASSWORD_LEN} karakter): ")
        if ask("Parolayı tekrar yazın: ") != first:
            raise SystemExit("Parolalar uyuşmuyor; kasa oluşturulmadı.")
        if confirm("Parola unutulursa kayıtlar açılamaz. Anladıysanız ANLADIM yazın: ").strip() != "ANLADIM":
            raise SystemExit("Onay verilmedi; kasa oluşturulmadı.")
        return ss.Vault.create(root, first)
    env = os.environ.get(ss.PASSWORD_ENV)
    for _ in range(1 if env else 3):
        try:
            return ss.Vault.open(root, env or ask("Deney kasası parolası: "))
        except ss.WrongPassword:
            print("Parola yanlış.")
    raise SystemExit("Kasa açılamadı.")


def build_app(args, bus):
    if getattr(args, "deney", False):
        from config import SETTINGS
        from ui.experiment import ExperimentApp

        return ExperimentApp(bus, open_vault(SETTINGS.experiment_dir))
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
    ap.add_argument("--deney", action="store_true",
                    help="deney modu: katılımcı akışı; kayıtlar şifreli (EXPERIMENT_DIR, parola sorulur)")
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
