/* Ortak çekirdek: API, olay akışı, sekmeler, oturum modeli (olay -> çizelge),
   zaman çizelgesi. Karar mantığı YOK: yalnızca Python'un logladığı olaylar
   gösterilir. Saf kısımlar (OturumModeli, yardımcılar) Node'da da yüklenir
   (tests/unit/test_ui_js.py). */
"use strict";

const SDS = (typeof window !== "undefined" ? window : globalThis).SDS = { ekranlar: {} };

/* --- yöntemler ---------------------------------------------------------- */

SDS.YONTEMLER = [
  { id: "vad_only", kod: "Y1", ad: "Yalnızca VAD", olasilik: false },
  { id: "duration", kod: "Y2", ad: "Süre eşiği", olasilik: false },
  { id: "acoustic", kod: "Y3", ad: "Bağlamsız sınıflandırıcı", olasilik: true },
  { id: "context", kod: "Y5", ad: "Bağlama duyarlı sınıflandırıcı", olasilik: true },
];
SDS.yontem = (id) => SDS.YONTEMLER.find((y) => y.id === id) || { id, kod: "?", ad: id || "bilinmiyor", olasilik: false };

SDS.DURUMLAR = {
  LISTEN: { ad: "Dinliyor", simge: "○" },
  THINKING: { ad: "Düşünüyor", simge: "◐" },
  SPEAK: { ad: "Konuşuyor", simge: "■" },
};
SDS.SINIFLAR = { backchannel: "geri bildirim", interruption: "söz kesme", other: "diğer" };
SDS.KARARLAR = { INTERRUPT: "▼ KES: asistan sustu", IGNORE: "▷ DEVAM: asistan sürdürdü", WAIT: "… bekliyor" };

SDS.sure = (sn) => {
  if (sn == null || !isFinite(sn)) return "–";
  const m = Math.floor(sn / 60), s = sn - 60 * m;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
};
SDS.ms = (v) => (v == null || !isFinite(v) ? "–" : `${Math.round(v)} ms`);
SDS.oran = (x, n, lo, hi) => {
  if (!n) return "– (0 örnek)";
  const yuzde = (v) => `%${Math.round(100 * v)}`;
  return `${x}/${n} (${yuzde(x / n)}; %95 GA ${yuzde(lo)}–${yuzde(hi)})`;
};

/* --- oturum modeli: olay listesi -> çizelge öğeleri ---------------------- */

class OturumModeli {
  constructor() { this.sifirla(); }

  sifirla() {
    this.meta = null;
    this.durum = "LISTEN";
    this.kullanici = [];   // {utt, bas, son, metin}
    this.asistan = [];     // {bas, son, metin, bitti, kesildi}
    this.isaretler = [];   // {t, tur: "kesti" | "devam", metin}
    this.kararlar = [];
    this.pencere = {};     // utt -> uygulanan decision_window
    this.sonKarar = null;
    this.altyazi = { kullanici: "", asistan: "" };
    this.son = 0;
    this.bitti = false;
    this.ozet = null;
  }

  /* Mikrofon ses zamanı (ms) -> oturum saati (sn): WAV hizalamasıyla aynı. */
  sesZamani(ms) {
    const m = this.meta;
    if (!m || m.mic_wav_offset_s == null || ms == null) return null;
    return (m.wav_epoch_offset_s || 0) + m.mic_wav_offset_s + ms / 1000;
  }

  uygula(e) {
    const t = e.elapsed_s;
    if (typeof t === "number") this.son = Math.max(this.son, t);
    switch (e.event) {
      case "ui_reset": this.sifirla(); break;
      case "session_start": this.meta = e; break;
      case "state_change": this.durum = e.to; break;
      case "vad_event": this._vad(e, t); break;
      case "asr_final": {
        const seg = this.kullanici.find((u) => u.utt === e.utt);
        if (seg && e.text) seg.metin = e.text;
        if (e.text) this.altyazi.kullanici = e.text;
        break;
      }
      case "tts_start": {
        const bas = e.sound_start_s != null ? e.sound_start_s : t;
        this.asistan.push({ bas, son: bas + (e.duration_ms || 0) / 1000, metin: e.text || "", bitti: false, kesildi: false });
        this.altyazi.asistan = e.text || "";
        break;
      }
      case "tts_end": {
        const seg = [...this.asistan].reverse().find((a) => !a.bitti && a.metin === e.text);
        if (seg) {
          seg.son = seg.bas + (e.played_ms || 0) / 1000;
          seg.bitti = true;
          seg.kesildi = e.completed === false;
        }
        break;
      }
      case "interrupt":
        this.isaretler.push({ t: e.interrupt_at_s != null ? e.interrupt_at_s : t, tur: "kesti",
          metin: e.counted_as === "THINKING" ? "▼ iptal" : "▼ kesildi",
          baslik: e.counted_as === "THINKING" ? "Asistan sesi başlamadan yanıt iptal edildi" : "Asistan sözü kesildi, sustu" });
        break;
      case "decision_window":
        if (e.applied) this.pencere[e.utt] = e;
        break;
      case "decision": {
        const k = { ...e, pencere: this.pencere[e.utt] || null };
        this.kararlar.push(k);
        this.sonKarar = k;
        if (e.decision === "IGNORE" && e.state === "SPEAK") this.isaretler.push({ t, tur: "devam", metin: "▷ devam", baslik: "Asistan konuşmayı sürdürdü (geri bildirim / diğer)" });
        const seg = this.kullanici.find((u) => u.utt === e.utt);
        if (seg && k.pencere && k.pencere.asr_text && !seg.metin) seg.metin = k.pencere.asr_text;
        if (k.pencere && k.pencere.asr_text) this.altyazi.kullanici = k.pencere.asr_text;
        break;
      }
      case "session_end": this.bitti = true; this.ozet = e; break;
      default: break;
    }
  }

  _vad(e, t) {
    if (e.kind === "SPEECH_START") {
      const onset = e.onset_ms != null ? e.onset_ms : e.audio_ms;
      let bas = this.sesZamani(onset);
      if (bas == null) bas = t - (e.audio_ms - onset) / 1000;
      this.kullanici.push({ utt: e.utt, bas, son: null, metin: "" });
    } else if (e.kind === "SPEECH_END") {
      const seg = this.kullanici.find((u) => u.utt === e.utt && u.son == null) ||
        [...this.kullanici].reverse().find((u) => u.son == null);
      if (seg) {
        const son = this.sesZamani(e.audio_ms);
        seg.son = son != null ? son : t;
      }
    }
  }

  /* Çizelge için öğeler (açık olanlar şimdiki ana kadar). */
  ogeler(simdi) {
    const out = [];
    for (const u of this.kullanici) out.push({ serit: "kullanici", bas: u.bas, son: u.son != null ? u.son : simdi, metin: u.metin, sinif: "kullanici" });
    for (const a of this.asistan) {
      const son = a.bitti ? a.son : Math.min(a.son, simdi);
      out.push({ serit: "asistan", bas: a.bas, son, metin: a.metin, sinif: "asistan" + (a.kesildi ? " kesildi" : "") });
    }
    return out;
  }
}
SDS.OturumModeli = OturumModeli;

if (typeof module !== "undefined") module.exports = SDS;

/* --- tarayıcı kısmı -------------------------------------------------------- */

if (typeof document !== "undefined") {
  SDS.ANAHTAR = document.querySelector('meta[name="anahtar"]').content;

  SDS.api = async (yol, govde) => {
    const istek = { headers: { "X-Anahtar": SDS.ANAHTAR } };
    if (govde !== undefined) {
      istek.method = "POST";
      istek.headers["Content-Type"] = "application/json";
      istek.body = JSON.stringify(govde);
    }
    const yanit = await fetch(yol, istek);
    const veri = await yanit.json().catch(() => ({ hata: `yanıt okunamadı (${yanit.status})` }));
    if (!yanit.ok) throw new Error(veri.hata || `HTTP ${yanit.status}`);
    return veri;
  };
  SDS.sesAdresi = (oturum) => `/api/ses?oturum=${encodeURIComponent(oturum)}&anahtar=${encodeURIComponent(SDS.ANAHTAR)}`;

  SDS.el = (etiket, ozellik = {}, ...cocuklar) => {
    const d = document.createElement(etiket);
    for (const [k, v] of Object.entries(ozellik)) {
      if (k === "sinif") d.className = v;
      else if (k === "metin") d.textContent = v;
      else if (k.startsWith("on")) d.addEventListener(k.slice(2), v);
      else if (v !== false && v != null) d.setAttribute(k, v === true ? "" : v);
    }
    for (const c of cocuklar.flat()) if (c != null) d.append(c.nodeType ? c : document.createTextNode(String(c)));
    return d;
  };

  SDS.mesaj = (tur, baslik, metin) => SDS.el("div", { sinif: "mesaj" + (tur === "hata" ? " hata" : ""), role: tur === "hata" ? "alert" : "status" },
    SDS.el("strong", { metin: (tur === "hata" ? "Hata: " : "Uyarı: ") + baslik }), metin || "");

  /* Veri uyarısı: her tabloda görünür. */
  SDS.veriUyarisi = (ek) => SDS.mesaj("uyari", "Tek konuşmacı, az örnek.",
    "Sonuçlar yalnızca hat denemesidir; model demo amaçlıdır ve başarı ölçüsü değildir." + (ek ? " " + ek : ""));

  /* --- zaman çizelgesi ---------------------------------------------------- */

  class Cizelge {
    /* seritler: [{id, ad}], secenek: {tikla(t)} */
    constructor(kap, seritler, secenek = {}) {
      this.kap = kap;
      this.seritler = seritler;
      this.secenek = secenek;
      kap.classList.add("cizelge");
      kap.replaceChildren();
      this.ustBosluk = SDS.el("div", { sinif: "ust-bosluk" });
      this.izler = {};
      kap.append(this.ustBosluk);
      for (const s of seritler) {
        const iz = SDS.el("div", { sinif: "iz" });
        this.izler[s.id] = iz;
        kap.append(SDS.el("div", { sinif: "serit" }, SDS.el("div", { sinif: "serit-ad", metin: s.ad }), iz));
      }
      this.eksenIz = SDS.el("div", { sinif: "iz" });
      kap.append(SDS.el("div", { sinif: "eksen" }, SDS.el("div"), this.eksenIz));
      this.isaretKatmani = SDS.el("div", { sinif: "isaretler" });
      kap.append(this.isaretKatmani);
      if (secenek.tikla) {
        kap.addEventListener("click", (ev) => {
          const iz = this.eksenIz.getBoundingClientRect();
          if (ev.clientX < iz.left || !this.aralik) return;
          const oran = (ev.clientX - iz.left) / iz.width;
          secenek.tikla(this.aralik[0] + oran * (this.aralik[1] - this.aralik[0]));
        });
      }
    }

    /* ogeler: [{serit, bas, son, metin, sinif, baslik}], isaretler: [{t, tur, metin}] */
    ciz(ogeler, isaretler, t0, t1, oynatma = null) {
      this.aralik = [t0, t1];
      const yuzde = (t) => `${(100 * (t - t0)) / (t1 - t0)}%`;
      for (const iz of Object.values(this.izler)) iz.replaceChildren();
      for (const o of ogeler) {
        if (o.son < t0 || o.bas > t1 || !this.izler[o.serit]) continue;
        const bas = Math.max(o.bas, t0), son = Math.min(Math.max(o.son, o.bas + 0.05), t1);
        const d = SDS.el("div", { sinif: "oge " + (o.sinif || ""), title: o.baslik || o.metin || "", metin: o.metin || "" });
        d.style.left = yuzde(bas);
        d.style.width = `${(100 * (son - bas)) / (t1 - t0)}%`;
        this.izler[o.serit].append(d);
      }
      this.isaretKatmani.replaceChildren();
      const genislik = this.isaretKatmani.clientWidth || 1000;
      const sonX = [-Infinity, -Infinity];  // iki etiket satırı: yakın işaretlerin yazısı üst üste binmesin
      for (const m of [...isaretler].sort((a, b) => a.t - b.t)) {
        if (m.t < t0 || m.t > t1) continue;
        const x = ((m.t - t0) / (t1 - t0)) * genislik;
        const satir = x - sonX[0] >= 80 ? 0 : (x - sonX[1] >= 80 ? 1 : 0);
        sonX[satir] = x;
        const d = SDS.el("div", { sinif: "isaret " + m.tur + (satir ? " alt" : ""), title: m.baslik || "" },
          SDS.el("span", { metin: m.metin }));
        d.style.left = yuzde(m.t);
        this.isaretKatmani.append(d);
      }
      if (oynatma != null && oynatma >= t0 && oynatma <= t1) {
        const d = SDS.el("div", { sinif: "oynatma-cizgisi" });
        d.style.left = yuzde(oynatma);
        this.isaretKatmani.append(d);
      }
      this.eksenIz.replaceChildren();
      const aralik = t1 - t0;
      const adim = [1, 2, 5, 10, 15, 30, 60, 120, 300].find((a) => aralik / a <= 10) || 600;
      for (let t = Math.ceil(t0 / adim) * adim; t <= t1; t += adim) {
        const kenar = t - t0 < adim / 2 ? " bas" : (t1 - t < adim / 2 ? " son" : "");  // kenarda kesilmesin
        const s = SDS.el("span", { sinif: kenar.trim(), metin: SDS.sure(t).replace(/\.0$/, "") });
        s.style.left = yuzde(t);
        this.eksenIz.append(s);
      }
    }
  }
  SDS.Cizelge = Cizelge;

  /* --- olay akışı (SSE) --------------------------------------------------- */

  SDS.akis = {
    dinleyiciler: [],
    saat: null, saatAlindi: 0,
    simdi() {
      if (this.saat == null) return null;
      return this.saat + (performance.now() - this.saatAlindi) / 1000;
    },
    baslat() {
      const bant = document.getElementById("baglanti-bandi");
      const kaynak = new EventSource(`/api/olaylar?anahtar=${encodeURIComponent(SDS.ANAHTAR)}`);
      kaynak.onmessage = (m) => {
        const e = JSON.parse(m.data);
        if (e.event === "ui_dropped") {
          bant.hidden = false;
          bant.textContent = `Tarayıcı olaylara yetişemedi: ${e.count} olay gösterilmedi (ses ve kararlar etkilenmedi).`;
          return;
        }
        for (const f of this.dinleyiciler) f(e);
      };
      kaynak.addEventListener("saat", (m) => {
        const v = JSON.parse(m.data).t;
        this.saat = v;
        this.saatAlindi = performance.now();
      });
      kaynak.onerror = () => {
        bant.hidden = false;
        bant.textContent = "Sunucuyla bağlantı koptu; yeniden bağlanılıyor… (python app.py çalışıyor mu?)";
      };
      kaynak.onopen = () => { if (bant.textContent.startsWith("Sunucuyla")) bant.hidden = true; };
    },
  };

  /* --- sekmeler ----------------------------------------------------------- */

  SDS.sekmeGoster = () => {
    const ad = (location.hash || "#canli").slice(1).split("/")[0];
    const gecerli = ["canli", "oturumlar", "karsilastirma"].includes(ad) ? ad : "canli";
    for (const a of document.querySelectorAll("[data-sekme]")) {
      if (a.dataset.sekme === gecerli) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    }
    for (const s of document.querySelectorAll("[data-ekran]")) s.hidden = s.dataset.ekran !== gecerli;
    const ekran = SDS.ekranlar[gecerli];
    if (ekran && ekran.goster) ekran.goster();
  };

  document.addEventListener("DOMContentLoaded", async () => {
    try {
      SDS.durumBilgisi = await SDS.api("/api/durum");
    } catch (hata) {
      document.querySelector("main").prepend(SDS.mesaj("hata", "Sunucuya ulaşılamadı.", String(hata.message)));
      return;
    }
    if (SDS.durumBilgisi.mod === "oynat") {
      const bant = document.getElementById("oynatma-bandi");
      bant.hidden = false;
      document.getElementById("oynatma-adi").textContent = SDS.durumBilgisi.oynatilan || "";
    }
    for (const [ad, ekran] of Object.entries(SDS.ekranlar)) {
      if (ekran.kur) ekran.kur(document.getElementById(`ekran-${ad}`));
    }
    SDS.akis.baslat();
    window.addEventListener("hashchange", SDS.sekmeGoster);
    SDS.sekmeGoster();
  });
}
