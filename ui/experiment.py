"""Deney modu (python app.py --deney): katılımcı akışı.

Akış: kod -> bilgilendirme/onam -> ses kontrolü -> alıştırma -> A -> mola -> B
-> bitiş. Her katılımcı iki yöntemle (varsayılan Y1 vad_only ve Y5 context)
konuşur; sıra katılımcılar arasında dengelenir (az kullanılan sıra seçilir).
A ve B'de aynı senaryo, aynı kart dizisi, aynı istem ve süreler.

Kartlar ne söyleneceğini değil NE ZAMAN tepki verileceğini yazar; asistan
konuşurken ve çalan cümlede en az EXPERIMENT_CARD_MIN_REMAINING_S kalmışsa
çıkar. Oturumun son EXPERIMENT_FREE_S saniyesi kartsız serbest konuşmadır.

Katılımcı ekranına yalnızca durum, kart ve ilerleme gider: olay yoluna
(SSE) kelime, karar ya da yöntem adı YAYINLANMAZ; deney açıkken diğer
ekranların API'leri kapalıdır (423). Araştırmacı kayıtları sonra Oturumlar
ekranında görür.

Kayıtlar yalnızca şifreli (modules/secure_store.py). Durum dosyası
(durum.json: kod, adımlar, sıra, zamanlar; ad ve metin YOK) her adımda atomik
yazılır. Yarıda kesilen oturum (Ctrl+C, hata, çökme) "eksik" işaretlenir;
adım yeniden yapılabilir ya da eksik bırakılıp geçilebilir.

"Ekip denemesi" (E01, ...) ile "katılımcı" (K01, ...) ayrıdır; katılımcı modu
ETHICS_APPROVAL (etik kurul onay bilgisi) config'e girilmeden başlamaz.
"""

import hashlib
import json
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np

from config import SETTINGS
from modules import secure_store as ss
from ui import sessions
from ui.live import LiveApp, message
from ui.server import ApiError

STEPS = ("onam", "ses_kontrolu", "alistirma", "A", "mola", "B", "bitis")
SESSION_STEPS = ("alistirma", "A", "B")
STEP_TITLES = {"onam": "Bilgilendirme", "ses_kontrolu": "Ses kontrolü", "alistirma": "Alıştırma", "A": "Birinci konuşma",
               "mola": "Mola", "B": "İkinci konuşma", "bitis": "Bitiş"}
CODE_PATTERNS = {"katilimci": r"K\d{2,3}", "ekip": r"E\d{2,3}"}
STATE_FILE = "durum.json"

# Kart: (ne zaman, ne yapın); niyet analizde kartın beklenen sınıfı (etiket DEĞİL).
CARDS = {
    "geri_bildirim": ("Şimdi, asistan konuşurken dinlediğinizi kısaca belli edin.", "Sözünü kesmeyin; devam etsin."),
    "onay": ("Şimdi, asistan konuşurken söylediğini onayladığınızı belli edin.", "Sözünü kesmeyin."),
    "kes_sor": ("Şimdi asistanın sözünü kesin.", "Ondan başka bir şey isteyin."),
    "kes_duzelt": ("Şimdi asistanın sözünü kesin.", "Söylediği bir şeyi düzeltin."),
}
INTENT = {"geri_bildirim": "backchannel", "onay": "backchannel", "kes_sor": "interruption", "kes_duzelt": "interruption"}
SCENARIO = {
    "id": "dis_klinigi_v1",
    "baslik": "Diş kliniğini arıyorsunuz",
    "metin": "Papatya Diş Kliniği'nin asistanıyla konuşun: randevu alın, çalışma saatlerini ve adresi sorun. "
             "Gerçek adınızı söylemeyin; isim sorulursa “Deniz” deyin.",
}
SCENARIO_CARDS = ("geri_bildirim", "kes_sor", "onay", "geri_bildirim", "kes_duzelt", "geri_bildirim", "kes_sor", "onay")
PRACTICE_CARDS = ("geri_bildirim", "kes_sor")
CARD_DELAY_S = 0.5        # cümle başladıktan bu kadar sonra (katılımcı asistanı duymuş olsun)
CARD_MAX_S = 6.0          # kart en çok bu kadar görünür
CARD_AFTER_SPEECH_S = 1.2  # katılımcı konuşmaya başladıktan sonra kart kapanır
HOP_TEST = "Merhaba, sesimi duyuyorsanız devam edebilirsiniz."


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def valid_code(code: str, mode: str) -> bool:
    import re

    return mode in CODE_PATTERNS and bool(re.fullmatch(CODE_PATTERNS[mode], code or ""))


def choose_order(root: Path, methods: tuple) -> list:
    """Katılımcı modunda iki sıradan (AB, BA) daha az kullanılanı; eşitse AB. Çekilen katılımcı
    tools/delete_participant.py ile silinir ve sayımdan düşer."""
    ab, ba = list(methods), list(reversed(methods))
    counts = {tuple(ab): 0, tuple(ba): 0}
    for path in Path(root).glob(f"*/{STATE_FILE}"):
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if d.get("mod") == "katilimci" and tuple(d.get("sira", ())) in counts:
            counts[tuple(d["sira"])] += 1
    return ab if counts[tuple(ab)] <= counts[tuple(ba)] else ba


class Participant:
    """durum.json: kod, mod, sıra, adımlar (deneme listesiyle). Ad ve metin yok."""

    def __init__(self, path: Path, data: dict):
        self.path = Path(path)
        self.data = data

    @property
    def dir(self) -> Path:
        return self.path.parent

    @property
    def code(self) -> str:
        return self.data["kod"]

    @classmethod
    def create(cls, root: Path, code: str, mode: str, order: list, ethics: str | None) -> "Participant":
        d = Path(root) / code
        d.mkdir(parents=True, exist_ok=False)
        data = {"surum": 1, "kod": code, "mod": mode, "olusturma": _now_iso(), "etik_onay": ethics or None,
                "sira": order, "senaryo": SCENARIO["id"],
                "adimlar": {s: {"durum": "bekliyor", "denemeler": []} for s in STEPS}}
        p = cls(d / STATE_FILE, data)
        p.save()
        return p

    @classmethod
    def load(cls, path: Path) -> "Participant":
        p = cls(path, json.loads(Path(path).read_text(encoding="utf-8")))
        p.recover()
        return p

    def save(self) -> None:
        _atomic_json(self.path, self.data)

    def recover(self) -> bool:
        """Program beklenmedik kapandıysa süren deneme 'eksik', adım 'yarim' olur."""
        changed = False
        for name in SESSION_STEPS:
            step = self.data["adimlar"][name]
            for attempt in step["denemeler"]:
                if attempt["durum"] == "suruyor":
                    attempt.update(durum="eksik", sebep="program beklenmedik kapandı", bitis=attempt.get("bitis"))
                    step["durum"] = "yarim"
                    changed = True
        if changed:
            self.save()
        return changed

    def step(self, name: str) -> dict:
        return self.data["adimlar"][name]

    def current(self) -> str | None:
        for name in STEPS:
            if self.step(name)["durum"] not in ("tamam", "atlandi"):
                return name
        return None

    def method_for(self, step: str, practice_method: str) -> str:
        if step == "alistirma":
            return practice_method
        return self.data["sira"][0 if step == "A" else 1]


class Runner(threading.Thread):
    """Bir deney oturumunun süresi, kartları ve şifreli ses ara kaydı. Karar
    thread'ini beklemez: olaylar kuyruktan okunur."""

    def __init__(self, controller, cards: tuple, duration_s: float, free_s: float, checkpoint_s: float,
                 min_remaining_s: float, publish, on_timeout):
        super().__init__(daemon=True)
        self.c = controller
        self.cards = list(cards)
        self.duration_s = duration_s
        self.card_until_s = max(0.0, duration_s - free_s)
        self.checkpoint_s = checkpoint_s
        self.min_remaining_s = min_remaining_s
        self.publish = publish
        self.on_timeout = on_timeout
        self.events = queue.Queue()
        self.stop_flag = threading.Event()
        self.card = None  # {"id", "ne", "yap", "niyet", "t", "sira"}
        self.next_card = 0
        self.free = False
        self.t0 = None  # oturum saati (elapsed_s) başlangıcı: session_start
        self._sentence = None  # (başlangıç_s, bitiş_s, tur)
        self._carded_turns = set()
        self._user_speech_at = None
        self._last_checkpoint = time.perf_counter()

    def observe(self, record: dict) -> None:
        self.events.put_nowait(record)

    def now(self) -> float:
        return self.c.logger.elapsed(time.perf_counter())

    def elapsed(self) -> float:
        return 0.0 if self.t0 is None else max(0.0, self.now() - self.t0)

    def remaining(self) -> float:
        return max(0.0, self.duration_s - self.elapsed())

    def _drain(self) -> None:
        while True:
            try:
                e = self.events.get_nowait()
            except queue.Empty:
                return
            kind = e.get("event")
            if kind == "session_start" and self.t0 is None:
                self.t0 = e.get("elapsed_s", self.now())
            elif kind == "tts_start":
                start = e.get("sound_start_s", e.get("elapsed_s"))
                self._sentence = (start, start + (e.get("duration_ms") or 0) / 1000.0, e.get("utt"))
            elif kind == "tts_end" or kind == "turn_end":
                self._sentence = None
                if self.card:
                    self._hide("cumle_bitti")
            elif kind == "vad_event" and e.get("kind") == "SPEECH_START":
                self._user_speech_at = e.get("elapsed_s", self.now())

    def _show(self, now: float, remaining: float) -> None:
        cid = self.cards[self.next_card]
        ne, yap = CARDS[cid]
        self.card = {"id": cid, "ne": ne, "yap": yap, "niyet": INTENT[cid], "t": now, "sira": self.next_card + 1}
        self.next_card += 1
        self._user_speech_at = None
        self.c.logger.log("deney_kart", kart=cid, niyet=INTENT[cid], sira=self.card["sira"],
                          cumlede_kalan_s=round(remaining, 2), tur=self._sentence[2] if self._sentence else None)
        self.publish({"event": "deney_kart", "kart": {"ne": ne, "yap": yap, "sira": self.card["sira"],
                                                      "toplam": len(self.cards)}})

    def _hide(self, reason: str) -> None:
        if self.card is None:
            return
        self.c.logger.log("deney_kart_kapandi", kart=self.card["id"], sira=self.card["sira"], sebep=reason)
        self.card = None
        self.publish({"event": "deney_kart", "kart": None})

    def step(self) -> None:
        """Bir döngü adımı (testler doğrudan çağırır)."""
        self._drain()
        if self.t0 is None:
            return
        now, el = self.now(), self.elapsed()
        if el >= self.duration_s:
            self._hide("sure_doldu")
            self.on_timeout()
            self.stop_flag.set()
            return
        if not self.free and el >= self.card_until_s:
            self.free = True
            self._hide("serbest_bolum")
            self.c.logger.log("deney_serbest", baslangic_s=round(el, 2))
            self.publish({"event": "deney_serbest"})
        if self.card:
            if now - self.card["t"] >= CARD_MAX_S:
                self._hide("zaman_asimi")
            elif self._user_speech_at is not None and now - self._user_speech_at >= CARD_AFTER_SPEECH_S:
                self._hide("konustu")
        elif not self.free and self.next_card < len(self.cards) and self._sentence is not None:
            start, end, turn = self._sentence
            remaining = end - now
            if now - start >= CARD_DELAY_S and remaining >= self.min_remaining_s and turn not in self._carded_turns:
                self._carded_turns.add(turn)  # asistanın her turunda en çok bir kart
                self._show(now, remaining)
        if self.checkpoint_s and time.perf_counter() - self._last_checkpoint >= self.checkpoint_s:
            self._last_checkpoint = time.perf_counter()
            try:  # yarıda kesilirse ses de en çok checkpoint_s kadar kaybolur
                self.c.store.save_wav(self.c.recorder, self.c.session_id)
            except Exception as exc:
                print(f"[deney] ses ara kaydı yazılamadı: {exc!r}")

    def run(self) -> None:
        while not self.stop_flag.is_set():
            self.step()
            self.stop_flag.wait(0.05)


class ExperimentApp(LiveApp):
    mode = "canli"

    def __init__(self, bus, vault, experiment_dir: Path | None = None, ethics: str | None = None,
                 session_s: float | None = None, free_s: float | None = None, practice_s: float | None = None,
                 checkpoint_s: float | None = None, min_remaining_s: float | None = None, prompt_path: Path | None = None,
                 **live_kwargs):
        factory = live_kwargs.pop("components_factory", None)
        if factory is None:
            from ui.live import default_components as factory

        def components_no_debug():
            # Şifresiz debug WAV'ı (results/debug/utt_<n>.wav) deneyde KAPALI.
            parts = factory()
            parts["asr"].save_debug = False
            return parts

        super().__init__(bus, components_factory=components_no_debug, **live_kwargs)
        self.vault = vault
        self.root = Path(experiment_dir or SETTINGS.experiment_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.ethics = SETTINGS.ethics_approval if ethics is None else ethics
        self.session_s = SETTINGS.experiment_session_s if session_s is None else session_s
        self.free_s = SETTINGS.experiment_free_s if free_s is None else free_s
        self.practice_s = SETTINGS.experiment_practice_s if practice_s is None else practice_s
        self.checkpoint_s = SETTINGS.experiment_checkpoint_s if checkpoint_s is None else checkpoint_s
        self.min_remaining_s = SETTINGS.experiment_card_min_remaining_s if min_remaining_s is None else min_remaining_s
        path = Path(prompt_path or SETTINGS.experiment_prompt_path)
        self.prompt = path.read_text(encoding="utf-8").strip()
        self.prompt_hash = hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()[:12]
        self.info_text = (SETTINGS.base_dir / "prompts" / "deney_bilgilendirme_tr.txt").read_text(encoding="utf-8").strip()
        self.source = sessions.Source(self.sessions_dir, self.root, vault)
        self.flow = None  # açık katılımcı (Participant)
        self.runner = None
        self._end_reason = None
        self._xlock = threading.RLock()
        self._saved_prompt = None
        # Deney açıkken diğer ekranların API'leri kapalı (katılımcı görmesin).
        for route in ("/api/oturumlar", "/api/oturum", "/api/karsilastirmalar", "/api/karsilastirma", "/api/seviye"):
            self.get_routes[route] = self._locked(self.get_routes[route])
        self.post_routes["/api/baslat"] = self._locked(self.post_routes["/api/baslat"])
        self.get_routes["/api/deney"] = self.experiment_status
        self.post_routes.update({
            "/api/deney/ac": self.open_participant, "/api/deney/onam": self.consent,
            "/api/deney/ses-test": self.sound_test, "/api/deney/ses-tamam": self.sound_done,
            "/api/deney/baslat": self.start_step, "/api/deney/bitir": lambda b: self.end_step("erken"),
            "/api/deney/kes": lambda b: self.end_step("kes"), "/api/deney/yeniden": self.retry_step,
            "/api/deney/atla": self.skip_step, "/api/deney/devam": self.continue_step,
            "/api/deney/kapat": self.close_flow,
        })

    # --- kilit -----------------------------------------------------------------------

    def _locked(self, route):
        def guarded(arg):
            if self.flow is not None:
                raise ApiError(423, "deney sürüyor: bu ekran deney bitince açılır")
            return route(arg)
        return guarded

    def audio_path(self, session):
        return None if self.flow is not None else super().audio_path(session)

    def audio_data(self, session):
        return None if self.flow is not None else super().audio_data(session)

    def status(self, query: dict) -> dict:
        st = super().status(query)
        st["deney"] = {"acik": self.flow is not None}
        if self.flow is not None and st.get("oturum"):
            st["oturum"] = dict(st["oturum"], yontem=None)  # katılımcı ekranına yöntem adı gitmez
        return st

    # --- durum -----------------------------------------------------------------------

    def experiment_status(self, query: dict) -> dict:
        with self._xlock:
            p = self.flow
            out = {
                "acik": p is not None,
                "etik_onay_var": bool(self.ethics),
                "kasa_uyarisi": ss.FORGET_WARNING,
                "hazir": self.ready,
                "kayitli": sorted(x.parent.name for x in self.root.glob(f"*/{STATE_FILE}")),
            }
            if p is None:
                return out
            cur = p.current()
            running = self.running and self.runner is not None
            out.update({
                "kod": p.code, "mod": p.data["mod"], "adim": cur,
                "adimlar": [{"ad": s, "baslik": STEP_TITLES[s], "durum": p.step(s)["durum"]} for s in STEPS],
                "ilerleme": {"sira": STEPS.index(cur) + 1 if cur else len(STEPS), "toplam": len(STEPS)},
                "bilgilendirme": self.info_text if cur == "onam" else None,
                "senaryo": {k: SCENARIO[k] for k in ("baslik", "metin")} if cur in SESSION_STEPS else None,
                "oturum": {
                    "calisiyor": running,
                    "kalan_s": round(self.runner.remaining(), 1) if running else None,
                    "sure_s": self.practice_s if cur == "alistirma" else self.session_s,
                    "serbest": bool(running and self.runner.free),
                    "kart": ({k: self.runner.card[k] for k in ("ne", "yap", "sira")} | {"toplam": len(self.runner.cards)})
                    if running and self.runner.card else None,
                    "durum": self.controller.state if running else None,
                },
                "son_deneme": (p.step(cur)["denemeler"][-1] if cur and p.step(cur)["denemeler"] else None),
            })
            return out

    # --- akış ------------------------------------------------------------------------

    def open_participant(self, body: dict) -> dict:
        code, mode = (body.get("kod") or "").strip().upper(), body.get("mod")
        with self._xlock:
            if self.flow is not None:
                raise ApiError(409, f"{self.flow.code} açık; önce kapatın")
            if not valid_code(code, mode):
                raise ApiError(400, "kod biçimi: katılımcı K01, ekip denemesi E01 (ad yazmayın)")
            if mode == "katilimci" and not self.ethics:
                raise ApiError(409, "Etik kurul onay bilgisi girilmeden katılımcı modu başlamaz: "
                                    "ETHICS_APPROVAL ortam değişkenine kurul, tarih ve karar numarasını yazın.")
            path = self.root / code / STATE_FILE
            if path.is_file():
                p = Participant.load(path)
                if p.data["mod"] != mode:
                    raise ApiError(409, f"{code} '{p.data['mod']}' modunda kayıtlı")
                resumed = True
            else:
                order = choose_order(self.root, SETTINGS.experiment_methods) if mode == "katilimci" \
                    else list(SETTINGS.experiment_methods)
                p = Participant.create(self.root, code, mode, order, self.ethics if mode == "katilimci" else None)
                resumed = False
            self.flow = p
            self.bus.reset()
            return {"kod": code, "devam": resumed, "adim": p.current()}

    def _require(self, step: str | tuple) -> Participant:
        p = self.flow
        if p is None:
            raise ApiError(409, "açık katılımcı yok")
        steps = (step,) if isinstance(step, str) else step
        if p.current() not in steps:
            raise ApiError(409, f"şu anki adım: {STEP_TITLES.get(p.current(), p.current())}")
        return p

    def _mark(self, p: Participant, step: str, **fields) -> None:
        p.step(step).update(durum="tamam", zaman=_now_iso(), **fields)
        p.save()

    def consent(self, body: dict) -> dict:
        with self._xlock:
            p = self._require("onam")
            if body.get("onay") is not True:
                raise ApiError(400, "devam etmek için onay kutusu işaretlenmeli")
            self._mark(p, "onam")
            return {"adim": p.current()}

    def sound_test(self, body: dict) -> dict:
        with self._xlock:
            self._require("ses_kontrolu")
            if not self.ready:
                raise ApiError(409, "sistem hazır değil")
            if body.get("tur") == "hoparlor":
                audio, sr = self.components["tts"].synthesize(HOP_TEST)
                self.components["speaker"].play(audio, sr)
                return {"tamam": True}
            return self._measure_mic()

    def _measure_mic(self, seconds: float = 2.0) -> dict:
        mic = self.components["mic"]
        try:
            mic.start()
        except Exception as exc:
            raise ApiError(409, f"Mikrofon açılamadı: {exc}")
        chunks, deadline = [], time.perf_counter() + seconds + 1.0
        try:
            while sum(len(c) for c in chunks) < seconds * mic.sample_rate and time.perf_counter() < deadline:
                chunk = mic.read_chunk(timeout=0.2)
                if chunk is not None:
                    chunks.append(np.asarray(chunk, dtype=np.float32).reshape(-1))
        finally:
            mic.stop()
        if not chunks:
            return {"tamam": False, "neden": "Mikrofondan ses gelmiyor."}
        x = np.concatenate(chunks)
        if not np.any(x):
            return {"tamam": False, "neden": "Mikrofon izni yok gibi: yalnızca sessizlik geliyor."}
        n = max(1, int(mic.sample_rate * 0.02))
        frames = x[: len(x) // n * n].reshape(-1, n)
        db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-20)
        peak = float(np.max(db))
        ok = peak > -45.0
        return {"tamam": ok, "tepe_db": round(peak, 1),
                "neden": None if ok else "Ses çok kısık: mikrofona biraz daha yakın, normal sesle konuşun."}

    def sound_done(self, body: dict) -> dict:
        with self._xlock:
            p = self._require("ses_kontrolu")
            self._mark(p, "ses_kontrolu")
            return {"adim": p.current()}

    def continue_step(self, body: dict) -> dict:
        with self._xlock:
            p = self._require(("mola", "bitis"))
            step = p.current()
            self._mark(p, step)
            return {"adim": p.current()}

    def retry_step(self, body: dict) -> dict:
        with self._xlock:
            p = self._require(SESSION_STEPS)
            step = p.step(p.current())
            if step["durum"] != "yarim":
                raise ApiError(409, "yeniden yapılacak yarım adım yok")
            step["durum"] = "bekliyor"
            p.save()
            return {"adim": p.current()}

    def skip_step(self, body: dict) -> dict:
        with self._xlock:
            p = self._require(SESSION_STEPS)
            name = p.current()
            if p.step(name)["durum"] != "yarim":
                raise ApiError(409, "yalnızca yarım kalan adım eksik bırakılabilir")
            p.step(name).update(durum="atlandi", zaman=_now_iso(), aciklama="eksik bırakıldı")
            p.save()
            return {"adim": p.current()}

    def close_flow(self, body: dict) -> dict:
        # Kapatınca diğer ekranlar (tüm oturumların çözülmüş metinleri, yöntemler) açılır:
        # katılımcı ekranından yapılamasın diye kasa parolası istenir.
        try:
            ss.Vault.open(self.vault.root, str(body.get("parola") or ""))
        except ss.WrongPassword:
            raise ApiError(403, "kasa parolası gerekli: deneyi yalnızca araştırmacı kapatır") from None
        with self._xlock:
            if self.running:
                raise ApiError(409, "oturum sürüyor; önce bitirin")
            code = self.flow.code if self.flow else None
            self.flow = None
            self.bus.reset()
            return {"kapandi": code}

    # --- oturum ----------------------------------------------------------------------

    def _session_id(self, p: Participant, step: str) -> str:
        base = f"{p.code}-{step}-{time.strftime('%Y%m%d_%H%M%S')}"
        sid, i = base, 2
        while (p.dir / f"{sid}.jsonl.enc").exists():
            sid, i = f"{base}_{i}", i + 1
        return sid

    def start_step(self, body: dict) -> dict:
        with self._xlock:
            p = self._require(SESSION_STEPS)
            step_name = p.current()
            step = p.step(step_name)
            if step["durum"] == "yarim":
                raise ApiError(409, "bu adım yarım kaldı: yeniden yapın ya da eksik bırakın")
            if not self.ready:
                raise ApiError(409, "sistem hazır değil")
            if self.running:
                raise ApiError(409, "oturum zaten sürüyor")
            method = p.method_for(step_name, SETTINGS.experiment_practice_method)
            if method not in self.strategies:
                problem = self.method_errors.get(method, {}).get("ayrinti", method)
                raise ApiError(409, f"Bu adımın yöntemi hazır değil (model eksik). Araştırmacıya haber verin. {problem}")
            problem = self.preflight_mic()
            if problem:
                raise ApiError(409, f"{problem['ne']} {problem['yap']}")
            sid = self._session_id(p, step_name)
            step["denemeler"].append({"oturum": sid, "durum": "suruyor", "baslangic": _now_iso()})
            step["durum"] = "suruyor"
            p.save()  # oturum başlamadan önce: çökerse 'eksik' bulunur
            cards = PRACTICE_CARDS if step_name == "alistirma" else SCENARIO_CARDS
            duration = self.practice_s if step_name == "alistirma" else self.session_s
            free = 0.0 if step_name == "alistirma" else self.free_s
            extra = {"deney_kod": p.code, "deney_mod": p.data["mod"], "deney_asama": step_name,
                     "deney_senaryo": SCENARIO["id"], "deney_kartlar": list(cards), "deney_sure_s": duration,
                     "deney_serbest_s": free, "deney_istem": self.prompt_hash,
                     "deney_kart_kalan_s": self.min_remaining_s, "etik_onay": p.data.get("etik_onay")}
            controller_cls = self._controller_cls
            if controller_cls is None:
                from modules.controller import Controller as controller_cls
            llm = self.components["llm"]
            self._saved_prompt = getattr(llm, "system_prompt", None)
            llm.system_prompt = self.prompt  # A ve B'de aynı istem (2-3 cümlelik cevaplar)
            self.bus.reset()
            self._end_reason = None
            try:
                self.controller = controller_cls(ui=lambda line: None, components=self.components,
                                                 strategy=self.strategies[method], listener=self._listen,
                                                 session_id=sid, store=ss.SessionStore(self.vault, p.dir),
                                                 extra_start=extra)
            except Exception:
                llm.system_prompt = self._saved_prompt
                step["denemeler"][-1].update(durum="eksik", sebep="oturum açılamadı", bitis=_now_iso())
                step["durum"] = "yarim"
                p.save()
                raise
            self.runner = Runner(self.controller, cards, duration, free, self.checkpoint_s, self.min_remaining_s,
                                 self._publish, self._timeout)
            self._thread = threading.Thread(target=self._run_step, args=(self.controller, self.runner, p, step_name),
                                            daemon=True)
            self._thread.start()
            self.runner.start()
            return {"oturum": sid, "adim": step_name}

    def _publish(self, record: dict) -> None:
        self.bus.publish(record)

    def _listen(self, record: dict) -> None:
        """Logger dinleyicisi: hiçbir zaman beklemez. Katılımcı ekranına yalnızca
        durum gider (metin, karar, yöntem yayınlanmaz)."""
        runner = self.runner
        if runner is not None:
            runner.observe(record)
        if record.get("event") == "state_change":
            self.bus.publish({"event": "deney_durum", "durum": record.get("to")})

    def _timeout(self) -> None:
        if self._end_reason is None:
            self._end_reason = "sure"
        self.controller.request_stop()

    def _run_step(self, controller, runner, p: Participant, step_name: str) -> None:
        try:
            controller.run()
        except Exception as exc:
            self._end_reason = self._end_reason or "hata"
            self.session_error = message("hata", "Oturum hata ile bitti.", "Adımı yeniden yapın.", str(exc), priority=15)
            print(f"[deney] oturum hatası: {exc!r}")
        finally:
            runner.stop_flag.set()
            runner.join(timeout=2.0)
            llm = self.components["llm"]
            llm.system_prompt = self._saved_prompt
            reason = self._end_reason or "hata"
            with self._xlock:
                step = p.step(step_name)
                attempt = step["denemeler"][-1]
                done = reason in ("sure", "erken")
                attempt.update(durum="tamam" if done else "eksik", bitis=_now_iso(), sebep=reason,
                               kart_gosterilen=runner.next_card, sure_s=round(runner.elapsed(), 1),
                               planlanan_s=runner.duration_s)
                step["durum"] = "tamam" if done else "yarim"
                if done:
                    step["zaman"] = _now_iso()
                p.save()
            self.bus.publish({"event": "deney_bitti", "tamam": done})

    def end_step(self, reason: str) -> dict:
        with self._xlock:
            if not self.running or self.runner is None:
                raise ApiError(409, "süren deney oturumu yok")
            self._end_reason = reason
        return self.stop()

    def close(self) -> None:
        if self.running and self.runner is not None and self._end_reason is None:
            self._end_reason = "kapanis"  # Ctrl+C: deneme 'eksik'
        super().close()
