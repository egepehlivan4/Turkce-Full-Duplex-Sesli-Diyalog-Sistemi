"""YAPAY katılımcılarla uçtan uca deneme (gerçek katılımcı DEĞİL).

    python tests/e2e/yapay_deney.py <çıktı_klasörü> [--kisi 8] [--sure 16] [--port 8791]

1. Sahte donanımlı GERÇEK deney sunucusu (tests/unit/deney_sahte_sunucu.py)
   ayrı süreçte açılır; her yapay katılımcı HTTP API ile deneyi baştan sona
   yürür (kod, onam, ses, alıştırma, A, mola, B, bitiş). Biri B'de yarıda
   kesilir ve 'eksik' bırakılır; birinin Y5 oturumunda geri bildirim yoktur.
   Kayıtlar şifreli (parola SDS_PAROLA ya da varsayılan yapay parola).
2. Şifreli oturumlar açılır, asistan konuşurken başlayan konuşmalara rastgele
   (sabit seed) YAPAY etiket verilir (etiketleyiciler 'yapay', 'yapay2').
3. Çevrimdışı H1 için YAPAY oof.csv (Y3/Y5 olasılıkları rastgele) yazılır.
4. tools/final_analysis.py --yapay çalışır; her çıktı "YAPAY VERİ" işaretli.
Sonuçların hiçbir bilimsel anlamı yoktur; yalnızca hattın uçtan uca çalıştığını
gösterir.
"""

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

PASSWORD = "yapay-deney-parolasi"
CLASSES = ("backchannel", "interruption", "other")
SEED = 0


class Client:
    def __init__(self, port: int):
        self.base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(self.base + "/").read().decode("utf-8")
        self.key = re.search(r'name="anahtar" content="([^"]+)"', html).group(1)

    def call(self, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data, headers={
            "X-Anahtar": self.key, "Origin": self.base, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{path}: {e.code} {e.read().decode('utf-8')}") from e

    def status(self) -> dict:
        return self.call("/api/deney")

    def wait_end(self, timeout: float) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            st = self.status()
            if not (st.get("oturum") or {}).get("calisiyor"):
                return
            time.sleep(0.5)
        raise RuntimeError("oturum süresinde bitmedi")


def run_participant(c: Client, code: str, sure: float, drop_out: bool) -> None:
    c.call("/api/deney/ac", {"kod": code, "mod": "katilimci"})
    c.call("/api/deney/onam", {"onay": True})
    c.call("/api/deney/ses-test", {"tur": "mikrofon"})
    c.call("/api/deney/ses-tamam", {})
    c.call("/api/deney/baslat", {})  # alıştırma: kısa tutulur
    time.sleep(1.5)
    c.call("/api/deney/bitir", {})
    for step in ("A", "B"):
        c.call("/api/deney/baslat", {})
        if step == "B" and drop_out:
            time.sleep(sure / 3)
            c.call("/api/deney/kes", {})
            c.call("/api/deney/atla", {})  # eksik bırak
            break
        c.wait_end(sure + 30)
        if step == "A":
            c.call("/api/deney/devam", {})  # mola
    if c.status().get("adim") == "bitis":
        c.call("/api/deney/devam", {})
    c.call("/api/deney/kapat", {"parola": os.environ.get("SDS_PAROLA", PASSWORD)})


def collect(root: Path, port: int, n: int, sure: float, log) -> None:
    env = dict(os.environ, SDS_PAROLA=os.environ.get("SDS_PAROLA", PASSWORD),
               ETHICS_APPROVAL="YAPAY: deneme onayı (gerçek etik kurul onayı değil)")
    server = subprocess.Popen([sys.executable, "deney_sahte_sunucu.py", str(port), str(root), str(sure)],
                              cwd=REPO / "tests" / "unit", env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(100):
            try:
                c = Client(port)
                break
            except OSError:
                time.sleep(0.2)
        else:
            raise RuntimeError("sunucu açılmadı")
        for i in range(n):
            code = f"K{i + 1:02d}"
            t0 = time.monotonic()
            run_participant(c, code, sure, drop_out=(i == n - 1))
            print(f"{code}: tamam ({time.monotonic() - t0:.0f} sn)", flush=True)
    finally:
        server.send_signal(signal.SIGINT)
        server.wait(timeout=30)


def label(root: Path, labels_dir: Path, rng) -> list:
    """Asistan konuşurken başlayan konuşmalara YAPAY etiket. Dönüş: [(oturum, utt, etiket)]."""
    import final_analysis as fa
    import replay_session as rs
    from modules import secure_store as ss

    ss.unlock(root)
    labels_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for p in fa.participants(root):
        for step, sid in p["oturumlar"].items():
            if not sid:
                continue
            s = rs.load_session(p["dir"] / sid)
            no_bc = p["kod"] == "K02" and p["yontemler"][step] == "context"  # geri bildirimsiz katılımcı örneği
            rows, rows2 = [], []
            for u in rs.speak_onsets(s.events, s.timeline, s.alignment):
                lab = "interruption" if no_bc else str(rng.choice(CLASSES, p=[0.55, 0.35, 0.10]))
                lab2 = lab if rng.random() < 0.85 else str(rng.choice(CLASSES))
                rows.append({"session": sid, "utt": u["utt"], "onset_ms": u["onset_ms"], "label": lab, "labeler": "yapay"})
                rows2.append({"session": sid, "utt": u["utt"], "onset_ms": u["onset_ms"], "label": lab2, "labeler": "yapay2"})
                out.append((sid, u["utt"], lab))
            for name, data in (("yapay", rows), ("yapay2", rows2)):
                with open(labels_dir / f"{sid}_{name}.csv", "w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=["session", "utt", "onset_ms", "label", "labeler", "suspicious"])
                    w.writeheader()
                    w.writerows(data)
    return out


def synthetic_oof(model_dir: Path, items: list, rng) -> None:
    """YAPAY çevrimdışı tahminler (gerçek model değil): Y5, Y3'ten biraz ayırıcı."""
    model_dir.mkdir(parents=True, exist_ok=True)
    fields = ["set", "variant", "subset", "session", "utt", "window_ms", "label", "p_backchannel", "p_interruption",
              "p_other", "pred_class", "threshold", "threshold_source", "decision", "predict_ms"]
    rows = []
    for sid, utt, lab in items:
        for w in (300, 500, 750):
            for name, (a_int, a_non) in (("y3", ((4, 3), (3, 4))), ("y5", ((5, 2), (2, 5)))):
                p_int = float(rng.beta(*(a_int if lab == "interruption" else a_non)))
                p_bc = (1 - p_int) * 0.8
                probs = {"backchannel": p_bc, "interruption": p_int, "other": 1 - p_int - p_bc}
                rows.append({"set": name, "variant": "full", "subset": "all", "session": sid, "utt": utt, "window_ms": w,
                             "label": lab, **{f"p_{k}": round(v, 6) for k, v in probs.items()},
                             "pred_class": max(probs, key=probs.get), "threshold": 0.5, "threshold_source": "yapay",
                             "decision": "INTERRUPT" if p_int >= 0.5 else "IGNORE", "predict_ms": 0.05})
    with open(model_dir / "oof.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    meta = {"tool": "tests/e2e/yapay_deney.py", "note": "YAPAY VERİ: rastgele olasılıklar, gerçek model değil",
            "settings": {"yapay": True}, "warnings": ["YAPAY VERİ"]}
    (model_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--kisi", type=int, default=8)
    ap.add_argument("--sure", type=float, default=16.0, help="oturum süresi (sn; gerçek deneyde 300)")
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--yalniz-analiz", action="store_true", help="oturumlar zaten var: etiket + analizi yeniden çalıştır")
    args = ap.parse_args(argv)
    if args.yalniz_analiz:
        os.environ.setdefault("SDS_PAROLA", PASSWORD)
        return rerun(args.out.resolve())
    os.environ.setdefault("SDS_PAROLA", PASSWORD)
    out = args.out.resolve()
    root = out / "deney"
    if any(root.glob("*/durum.json")):
        raise SystemExit(f"{root} dolu; boş bir klasör verin")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sunucu.log", "w", encoding="utf-8") as log:
        collect(root, args.port, args.kisi, args.sure, log)
    rerun(out)


def rerun(out: Path) -> None:
    """Toplanmış oturumlarla etiket + yapay oof + analiz (sabit seed; yeniden çalıştırılabilir)."""
    import final_analysis as fa

    root = out / "deney"
    rng = np.random.default_rng(SEED)
    items = label(root, out / "labels", rng)
    print(f"YAPAY etiket: {len(items)} konuşma", flush=True)
    synthetic_oof(out / "model", items, rng)
    fa.main(["--model-dir", str(out / "model"), "--labels-dir", str(out / "labels"), "--labeler", "yapay",
             "--deney-klasoru", str(root), "--out", str(out / "analiz"), "--yapay"])


if __name__ == "__main__":
    main()
