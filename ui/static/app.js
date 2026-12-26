/* Ortak çekirdek: API, olay akışı, sekmeler, oturum modeli (olay -> çizelge),
   ses seviyesi deposu ve dalga çizimi (docs/tasarim/tasarim-ornegi.html).
   Karar mantığı YOK: yalnızca Python'un logladığı olaylar ve kaydedilen ses
   seviyesi gösterilir. Saf kısımlar Node'da da yüklenir (tests/unit/test_ui_js.py). */
"use strict";

const SDS = (typeof window !== "undefined" ? window : globalThis).SDS = { ekranlar: {} };

/* --- yöntemler ve metinler ---------------------------------------------- */

SDS.YONTEMLER = [
  { id: "vad_only", kod: "Y1", ad: "Yalnızca VAD", olasilik: false },
  { id: "duration", kod: "Y2", ad: "Süre eşiği", olasilik: false },
  { id: "acoustic", kod: "Y3", ad: "Ses ve kelime", olasilik: true },
  { id: "context", kod: "Y5", ad: "Bağlam dahil", olasilik: true },
];
SDS.yontem = (id) => SDS.YONTEMLER.find((y) => y.id === id) ||
  (id === "never" ? { id, kod: "", ad: "Yönergeli kayıt", olasilik: false } : { id, kod: "?", ad: id || "bilinmiyor", olasilik: false });
SDS.yontemAdi = (id) => { const y = SDS.yontem(id); return y.kod ? `${y.kod} ${y.ad}` : y.ad; };

SDS.DURUMLAR = { LISTEN: "Dinliyor", THINKING: "Düşünüyor", SPEAK: "Konuşuyor" };
SDS.AYLAR = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"];

/* 2,73 gibi: Türkçe ondalık virgül */
SDS.tr = (n, b = 2) => (n == null || !isFinite(n) ? "–" : n.toFixed(b).replace(".", ","));
/* dakika.saniye (örnekteki gibi 0.31) */
SDS.sa = (t) => (t == null || !isFinite(t) ? "–" : `${Math.floor(t / 60)}.${String(Math.floor(t % 60)).padStart(2, "0")}`);
SDS.ms = (v) => (v == null || !isFinite(v) ? "–" : `${Math.round(v)} ms`);
/* Karşılaştırma matrisinde bir hücre: compare_methods ile aynı tanım. Yanlış susma YALNIZCA
   geri bildirimde (INTERRUPT); söz kesmede devam yanlış; "other" ikisine de sayılmaz, kırmızı değil. */
SDS.kararHucresi = (karar, etiket) => {
  const sustu = karar === "INTERRUPT";
  if (etiket === "interruption") return { sustu, sayim: "yakalama", yanlis: !sustu };
  if (etiket === "backchannel") return { sustu, sayim: "yanlis_susma", yanlis: sustu };
  return { sustu, sayim: null, yanlis: false };
};
/* 20261225_225220 -> {gun: "25 Aralık", saat: "22.52"}; deney oturumu
   K01-A-20261226_101500 -> aynısı + {kod: "K01", asama: "A"} */
SDS.oturumTarihi = (id) => {
  const m = /^(?:([KE]\d{2,3})-([A-Za-z]+)-)?(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})/.exec(id || "");
  if (!m) return { gun: id || "", saat: "" };
  const t = { gun: `${Number(m[5])} ${SDS.AYLAR[Number(m[4]) - 1]}`, saat: `${m[6]}.${m[7]}` };
  if (m[1]) { t.kod = m[1]; t.asama = m[2]; }
  return t;
};
SDS.ASAMALAR = { alistirma: "alıştırma", A: "birinci", B: "ikinci" };
SDS.SAYILAR = ["sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz", "on"];
SDS.sayiYazi = (n) => (n >= 0 && n <= 10 ? SDS.SAYILAR[n] : String(n));

/* --- ses seviyesi: depo ve görsel ölçek ----------------------------------- */

/* Ölçek: sessizlik (gürültü tabanının biraz üstü) 0, oturumun en yüksek
   sesleri 1; arası dB'de doğrusal. Sessiz konuşma da görünür, ama tabanın
   altı (sessizlik, dijital sıfır) hiçbir zaman konuşma gibi yükselmez. */
SDS.yuzdelik = (sirali, q) => sirali[Math.min(sirali.length - 1, Math.max(0, Math.floor(q * (sirali.length - 1))))];
SDS.olcekHesapla = (degerler, kanal) => {
  const v = degerler.filter((x) => x != null && x > -99).sort((a, b) => a - b);  // dijital sıfır/dolgu hariç
  if (v.length < 25) return { taban: -60, tepe: -20 };
  const taban = kanal === "mic" ? Math.max(-80, SDS.yuzdelik(v, 0.2) + 6) : Math.max(-75, SDS.yuzdelik(v, 0.02));
  return { taban, tepe: Math.max(taban + 20, SDS.yuzdelik(v, 0.995)) };
};
SDS.olcekle = (db, o) => (db == null ? 0 : Math.min(1, Math.max(0, (db - o.taban) / (o.tepe - o.taban))));

class Seviye {
  constructor() { this.sifirla(); }
  sifirla() { this.t_bas = null; this.dt = 0.02; this.mic = []; this.hop = []; this.olcekler = null; this._boy = 0; }
  /* Canlı: {t_bas, dt, k0, mic, hop} parçaları */
  ekle(b) {
    if (this.t_bas == null || Math.abs(b.t_bas - this.t_bas) > 1e-6) { this.sifirla(); this.t_bas = b.t_bas; this.dt = b.dt; }
    for (let i = 0; i < b.mic.length; i++) { this.mic[b.k0 + i] = b.mic[i]; this.hop[b.k0 + i] = b.hop ? b.hop[i] : null; }
  }
  /* Kayıt: WAV'ın tamamı; t_bas = oturumun wav_epoch_offset_s */
  doldur(t_bas, v) { this.sifirla(); this.t_bas = t_bas; this.dt = v.dt; this.mic = v.mic; this.hop = v.hop || []; }
  get bos() { return this.t_bas == null || this.mic.length === 0; }
  olcek(kanal) {
    if (!this.olcekler || this.mic.length - this._boy > 50) {  // canlıda ara ara yenilenir
      const son = (a) => a.slice(Math.max(0, a.length - 15000));
      this.olcekler = { mic: SDS.olcekHesapla(son(this.mic), "mic"), hop: SDS.olcekHesapla(son(this.hop), "hop") };
      this._boy = this.mic.length;
    }
    return this.olcekler[kanal];
  }
  /* [s0, s1) aralığındaki en yüksek dB; veri yoksa null */
  deger(kanal, s0, s1) {
    const a = this[kanal];
    const k0 = Math.max(0, Math.floor((s0 - this.t_bas) / this.dt));
    const k1 = Math.min(a.length, Math.max(k0 + 1, Math.ceil((s1 - this.t_bas) / this.dt)));
    let en = null;
    for (let k = k0; k < k1; k++) { const x = a[k]; if (x != null && (en == null || x > en)) en = x; }
    return en;
  }
}
SDS.Seviye = Seviye;

/* --- karar metni: başlık, açıklama, ölçek ---------------------------------- */

SDS.kararAciklama = (k, meta) => {
  const yontem = meta ? meta.strategy : null;
  const metin = k.pencere && k.pencere.asr_text ? k.pencere.asr_text.trim() : "";
  const d = k.strategy_details || null;
  const out = { tur: k.decision === "INTERRUPT" ? "kes" : "devam", olasilik: null, kural: null, sure: k.decision_latency_ms, metin };
  if (k.source === "pre_audio") {
    return { ...out, tur: "iptal", baslik: "Yanıtı iptal etti", aciklama: "Asistan sesi başlamadan konuşulduğu için cevaptan vazgeçip dinledi." };
  }
  out.baslik = k.decision === "INTERRUPT" ? "Sustu" : "Konuşmaya devam etti";
  if (d && d.p_interruption != null) {
    out.olasilik = { p: d.p_interruption, esik: d.threshold };
    if (k.decision === "INTERRUPT") out.aciklama = metin ? `“${metin}” diye duyduğu sesi söz kesme saydı.` : "Duyduğu sesi söz kesme saydı (karar anında metin yoktu).";
    else {
      const sinif = (d.p_backchannel || 0) >= (d.p_other || 0) ? "geri bildirim" : "söz kesme olmayan bir ses";
      out.aciklama = metin ? `“${metin}” sesini ${sinif} saydı.` : `Sesi ${sinif} saydı.`;
    }
  } else if (yontem === "duration") {
    const esik = meta && meta.barge_in_min_duration_ms != null ? meta.barge_in_min_duration_ms : 600;
    const ses = k.voiced_ms;
    out.kural = { deger: ses, esik };
    out.aciklama = ses == null ? `Süre eşiği ${esik} ms.`
      : `Ses ${Math.round(ses)} ms sürdü, eşik ${esik} ms: ` + (k.decision === "INTERRUPT" ? "söz kesme saydı." : "kısa olduğu için devam etti.");
  } else if (yontem === "vad_only") {
    out.aciklama = "Y1 her sesi söz kesme sayar: ses başlayınca sustu.";
  } else {
    out.aciklama = metin ? `Duyulan: “${metin}”.` : "";
  }
  return out;
};

/* Etiket yerleşimi: yakın işaretlerin yazıları üst üste binmesin. Her işaret
   için satır seçilir (0 = orta, 1 = üst, 2 = alt); hiçbirine sığmazsa yazısız
   (yalnızca çizgi) kalır. ogeler: [{x, w}] (x'e göre sıralı) -> [satır|null] */
SDS.etiketYerlestir = (ogeler, bosluk = 8, satirlar = 3) => {
  const son = new Array(satirlar).fill(-Infinity);
  return ogeler.map((o) => {
    for (let r = 0; r < satirlar; r++) if (o.x >= son[r] + bosluk) { son[r] = o.x + o.w; return r; }
    return null;
  });
};

/* Kesilen cümle: çalınan oran kadarı + "–" (örnekteki "Tekrar ar–") */
SDS.kesikMetin = (metin, calinanMs, toplamMs) => {
  if (!metin) return metin;
  if (!toplamMs || calinanMs == null) return metin.endsWith("–") ? metin : metin + "–";
  const n = Math.max(1, Math.round(metin.length * Math.min(1, calinanMs / toplamMs)));
  return metin.slice(0, n).trimEnd() + "–";
};

/* --- oturum modeli: olay listesi -> çizelge -------------------------------- */

class OturumModeli {
  constructor() { this.sifirla(); }

  sifirla() {
    this.meta = null;
    this.durum = "LISTEN";
    this.kullanici = [];   // {utt, bas, son, metin}
    this.asistan = [];     // {bas, son, metin, sure, bitti, kesildi, calinan}
    this.isaretler = [];   // {t, tur: "kes" | "iptal" | "devam"}
    this.kararlar = [];
    this.pencere = {};     // utt -> uygulanan decision_window
    this.sonKarar = null;   // asistan konuşurken verilen son karar (kart)
    this.sonIptal = null;   // ondan sonra, asistan sesi başlamadan iptal edilen yanıt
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
        // eski loglarda utt yok: metni olmayan son biten konuşmaya bağla
        const seg = e.utt != null ? this.kullanici.find((u) => u.utt === e.utt)
          : [...this.kullanici].reverse().find((u) => u.son != null && !u.metin);
        if (seg && e.text) seg.metin = e.text;
        if (e.text) this.altyazi.kullanici = e.text;
        break;
      }
      case "tts_start": {
        const bas = e.sound_start_s != null ? e.sound_start_s : t;
        const sure = e.duration_ms || 0;
        this.asistan.push({ bas, son: bas + sure / 1000, metin: e.text || "", sure, bitti: false, kesildi: false });
        this.altyazi.asistan = e.text || "";
        break;
      }
      case "tts_end": {
        const seg = [...this.asistan].reverse().find((a) => !a.bitti && a.metin === e.text);
        if (seg) {
          seg.son = e.played_ms != null ? seg.bas + e.played_ms / 1000 : Math.max(seg.bas, t);  // eski log: played_ms yok
          seg.bitti = true;
          seg.kesildi = e.completed === false;
          if (seg.kesildi && this.altyazi.asistan === seg.metin) this.altyazi.asistan = SDS.kesikMetin(seg.metin, e.played_ms, seg.sure);
        }
        break;
      }
      case "interrupt": {
        // counted_as yoksa (eski log) phase "thinking" = asistan sesi başlamadan iptal
        const iptal = e.counted_as ? e.counted_as === "THINKING" : e.phase === "thinking";
        this.isaretler.push({ t: e.interrupt_at_s != null ? e.interrupt_at_s : t, tur: iptal ? "iptal" : "kes" });
        break;
      }
      case "decision_window":
        if (e.applied) this.pencere[e.utt] = e;
        break;
      case "decision": {
        const k = { ...e, pencere: this.pencere[e.utt] || null };
        this.kararlar.push(k);
        if (e.source === "pre_audio") this.sonIptal = k;  // kartın yerini almaz
        else { this.sonKarar = k; this.sonIptal = null; }
        if (e.decision === "IGNORE" && e.state === "SPEAK") this.isaretler.push({ t, tur: "devam" });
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
      if (bas == null) bas = e.audio_ms != null && onset != null ? t - (e.audio_ms - onset) / 1000 : t;  // eski log: ses zamanı yok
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

  /* Konuşma blokları (açık olanlar şimdiki ana kadar). */
  bloklar(simdi) {
    return {
      kullanici: this.kullanici.map((u) => ({ bas: u.bas, son: u.son != null ? u.son : simdi, metin: u.metin })),
      asistan: this.asistan.map((a) => ({
        bas: a.bas, son: a.bitti ? a.son : Math.min(a.son, simdi),
        metin: a.kesildi ? SDS.kesikMetin(a.metin, (a.son - a.bas) * 1000, a.sure) : a.metin,
      })),
    };
  }

  /* Aynı anda konuşulan aralıklar (çakışma bandı), loglardaki bloklardan */
  cakismalar(simdi) {
    const b = this.bloklar(simdi), out = [];
    for (const u of b.kullanici) for (const a of b.asistan) {
      const s = Math.max(u.bas, a.bas), e = Math.min(u.son, a.son);
      if (e > s) out.push([s, e]);
    }
    return out;
  }

  get kullaniciKonusuyor() { return this.kullanici.some((u) => u.son == null); }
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

  /* --- uyarılar: sahnenin üstünde tek satır; en önemlisi görünür ------------ */

  SDS.uyarilar = { sunucu: [], istemci: {}, dugmeler: {} };
  SDS.uyariKoy = (anahtar, m) => {
    if (m) SDS.uyarilar.istemci[anahtar] = m; else delete SDS.uyarilar.istemci[anahtar];
    SDS.uyariCiz();
  };
  SDS.uyariCiz = () => {
    const kutu = document.getElementById("uyarilar");
    const canli = document.getElementById("ekran-canli");
    const sunucu = canli && !canli.hidden ? SDS.uyarilar.sunucu : [];  // canlıya özgü uyarılar yalnızca canlıda
    const hepsi = [...sunucu, ...Object.values(SDS.uyarilar.istemci)].sort((a, b) => a.oncelik - b.oncelik);
    const imza = JSON.stringify(hepsi);
    if (imza === SDS.uyariCiz.son) return;  // açık "Ayrıntı" her yoklamada kapanmasın
    SDS.uyariCiz.son = imza;
    const satir = (m, ana) => {
      const li = SDS.el("div", { sinif: "uyari" + (m.tur === "hata" ? " hata" : ""), role: m.tur === "hata" && ana ? "alert" : null },
        SDS.el("b", { sinif: "rozet", metin: m.tur === "hata" ? "Hata" : "Uyarı" }),
        SDS.el("span", { sinif: "ne", metin: m.ne }), m.yap ? SDS.el("span", { sinif: "yap", metin: m.yap }) : null);
      const fn = m.dugme && SDS.uyarilar.dugmeler[m.dugme];
      if (fn) li.append(SDS.el("button", { sinif: "dugme", metin: fn.ad, onclick: fn.calistir }));
      if (m.ayrinti) li.append(SDS.el("details", { sinif: "ayrinti" }, SDS.el("summary", { metin: "Ayrıntı" }), SDS.el("p", { metin: m.ayrinti })));
      return li;
    };
    if (!hepsi.length) { kutu.hidden = true; kutu.replaceChildren(); return; }
    const parcalar = [satir(hepsi[0], true)];
    if (hepsi.length > 1) {
      parcalar[0].append(SDS.el("details", { sinif: "diger" }, SDS.el("summary", { metin: `${hepsi.length - 1} uyarı daha` }),
        SDS.el("div", { sinif: "diger-liste" }, ...hepsi.slice(1).map((m) => satir(m, false)))));
    }
    kutu.replaceChildren(...parcalar);
    kutu.hidden = false;
  };

  /* --- dalga çizimi (tasarım örneğinin ciz() fonksiyonu, gerçek seviyeyle) --- */

  const renk = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

  class Dalga {
    constructor(cv, canli) { this.cv = cv; this.canli = canli; }
    /* g: {t0, t1, simdi, model, seviye (Seviye|null), sesYok, son} */
    ciz(g) {
      const cv = this.cv, canli = this.canli;
      const dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
      if (!W || !H) return;
      if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
      const c = cv.getContext("2d");
      c.setTransform(dpr, 0, 0, dpr, 0, 0);
      c.clearRect(0, 0, W, H);
      const R = { g: renk("--gece"), g2: renk("--gece-2"), c: renk("--cizgi"), k: renk("--kullanici"), a: renk("--asistan") };
      const { t0, t1, simdi, model } = g;
      const px = parseFloat(getComputedStyle(document.querySelector("header")).paddingLeft);
      const fs = Math.max(13, Math.min(19, W / 100));
      const x0 = canli ? px + fs * 6 : px, x1 = canli ? W : W - px;
      const X = (s) => x0 + ((s - t0) / (t1 - t0)) * (x1 - x0);
      const ust = fs * 2.9, altb = fs * 4.4, m = ust + (H - ust - altb) * 0.5, gen = (H - ust - altb) * 0.5;
      const ek = canli ? simdi : g.son;
      const bloklar = model.bloklar(ek);
      this.olcu = { x0, x1, t0, t1 };

      // çakışan anlar (kullanıcı ve asistan aynı anda): loglardaki bloklardan
      c.fillStyle = R.g2;
      for (const [s, e0] of model.cakismalar(ek)) {
        const e = Math.min(e0, ek);
        if (e > s && X(e) > x0) c.fillRect(Math.max(x0, X(s)), ust * 0.25, X(e) - Math.max(x0, X(s)), H - altb * 0.55 - ust * 0.25);
      }
      // zaman ekseni
      c.font = `400 ${fs * 0.86}px Archivo`;
      c.textBaseline = "alphabetic";
      const ad = canli ? 2 : [5, 10, 15, 30, 60, 120].find((a) => (t1 - t0) / a <= 10) || 300;
      for (let s = Math.ceil(t0 / ad) * ad; s <= t1; s += ad) {
        if (!model.meta || s < 0 || s > ek || X(s) < x0 + fs) continue;  // oturum yokken eksen yok
        c.fillStyle = "#86a6af"; c.textAlign = "center"; c.fillText(SDS.sa(s), X(s), H - fs * 0.35);
        c.fillStyle = R.c; c.fillRect(X(s), H - fs * 1.75, 1, fs * 0.45);
      }
      // dalgalar: gerçek seviye (20 ms RMS, görsel ölçekli). Ses yoksa düz blok.
      const sev = g.seviye && !g.seviye.bos ? g.seviye : null;
      const adim = 3, taban = 0.012;
      if (sev) {
        const om = sev.olcek("mic"), oh = sev.olcek("hop"), dts = ((t1 - t0) / (x1 - x0)) * adim;
        for (let x = x0; x < x1; x += adim) {
          const s = t0 + ((x - x0) / (x1 - x0)) * (t1 - t0);
          if (s < 0 || s > ek) continue;
          const dm = sev.deger("mic", s, s + dts), dh = sev.deger("hop", s, s + dts);
          c.globalAlpha = !canli && simdi != null && s > simdi ? 0.45 : 1;
          if (dm != null) { const y = (taban + (1 - taban) * SDS.olcekle(dm, om)) * gen; c.fillStyle = R.k; c.fillRect(x, m - 2 - y, 2, y); }
          if (dh != null) { const y = (taban + (1 - taban) * SDS.olcekle(dh, oh)) * gen * 0.92; c.fillStyle = R.a; c.fillRect(x, m + 2, 2, y); }
        }
        c.globalAlpha = 1;
      } else if (g.sesYok) {
        const blok = (L, r, yukari) => {
          c.fillStyle = r; c.globalAlpha = 0.55;
          for (const b of L) {
            const s = Math.max(b.bas, t0), e = Math.min(b.son, ek, t1);
            if (e > s) c.fillRect(X(s), yukari ? m - 2 - gen * 0.3 : m + 2, X(e) - X(s), gen * 0.3);
          }
          c.globalAlpha = 1;
        };
        blok(bloklar.kullanici, R.k, true);
        blok(bloklar.asistan, R.a, false);
        c.fillStyle = R.c; c.fillRect(x0, m - 1, x1 - x0, 1);
        c.font = `560 ${fs}px Archivo`; c.textAlign = "right"; c.fillStyle = "#a9c3cb";
        c.fillText("ses yok", x1 - fs * 0.5, m - gen * 0.6);
      }
      // şerit adları
      if (canli) {
        c.textAlign = "left"; c.font = `560 ${fs}px Archivo`;
        c.fillStyle = R.k; c.fillText("Kullanıcı", px, m - fs * 0.8);
        c.fillStyle = R.a; c.fillText("Asistan", px, m + fs * 1.7);
      }
      // sözler: kullanıcı üstte, asistan altta; çakışırsa ikinci satır
      const soz = (L, r, y, yon) => {
        const son = [-1e9, -1e9];
        c.font = `520 ${fs * 1.06}px Archivo`; c.textAlign = "left";
        for (const b of L) {
          if (!b.metin || b.bas > ek || b.son < t0) continue;
          let x = Math.max(X(b.bas), x0), q = b.metin;
          const enc = canli ? 1e9 : Math.max(X(b.son) - X(b.bas), yon < 0 ? W * 0.085 : W * 0.1);
          if (!canli) while (c.measureText(q).width > enc && q.length > 3) q = q.slice(0, -2).trimEnd() + "…", q = q.replace(/…+$/, "…");
          const w = c.measureText(q).width;
          const k = son[0] + fs * 0.7 <= x ? 0 : 1;
          if (k && son[1] > x) x = son[1] + fs * 0.7;
          son[k] = x + w;
          c.fillStyle = r; c.fillText(q, x, y + yon * k * fs * 1.45);
        }
      };
      soz(bloklar.kullanici, R.k, ust - fs * 0.45, -1);
      soz(bloklar.asistan, R.a, H - altb + fs * 1.25, 1);
      // kararlar (loglardan): "Sustu" / "Devam etti"; iptal = kısa çizgi
      const f = canli ? fs * 1.25 : fs * 0.98, hh = f * 1.75;
      c.font = `700 ${f}px Archivo`;
      const isaretler = model.isaretler.filter((d) => d.t <= ek && d.t >= t0 && !(canli && X(d.t) < x0)).sort((a, b) => a.t - b.t);
      for (const d of isaretler) {
        const x = X(d.t);
        if (d.tur === "iptal") { c.fillStyle = "#86a6af"; c.fillRect(x, m - gen * 0.32, 2, gen * 0.64); continue; }
        c.fillStyle = d.tur === "kes" ? "#fff" : R.a;
        c.fillRect(x - 1.5, ust, 3, H - altb - ust);
      }
      const etiketli = isaretler.filter((d) => d.tur !== "iptal").map((d) => {
        const yazi = d.tur === "kes" ? "Sustu" : "Devam etti", w = c.measureText(yazi).width + f * 1.1, x = X(d.t);
        return { d, yazi, w, x: x + w > x1 ? x + 1.5 - w : x - 1.5 };  // sağ kenarda sola dön
      }).sort((a, b) => a.x - b.x);
      const satir = SDS.etiketYerlestir(etiketli, fs * 0.4, 3);
      etiketli.forEach((e, i) => {
        if (satir[i] == null) return;  // üç satıra da sığmadı: yalnızca çizgi
        const y = m + [0, -1.2, 1.2][satir[i]] * hh;
        c.fillStyle = e.d.tur === "kes" ? "#fff" : R.a;
        c.fillRect(e.x, y - hh / 2, e.w, hh);
        c.fillStyle = R.g; c.textAlign = "left"; c.fillText(e.yazi, e.x + f * 0.55, y + f * 0.36);
      });
      if (!canli && simdi != null) { c.fillStyle = "#fff"; c.fillRect(X(simdi) - 1, ust * 0.1, 2, H - fs * 2.2); }
    }
    /* tıklanan x -> oturum saati */
    zaman(offsetX) {
      const o = this.olcu;
      if (!o) return null;
      return o.t0 + ((Math.min(o.x1, Math.max(o.x0, offsetX)) - o.x0) / (o.x1 - o.x0)) * (o.t1 - o.t0);
    }
  }
  SDS.Dalga = Dalga;

  /* --- olay akışı (SSE) --------------------------------------------------- */

  SDS.akis = {
    dinleyiciler: [],
    saat: null, saatAlindi: 0,
    simdi() {
      if (this.saat == null) return null;
      return this.saat + (performance.now() - this.saatAlindi) / 1000;
    },
    baslat() {
      const kaynak = new EventSource(`/api/olaylar?anahtar=${encodeURIComponent(SDS.ANAHTAR)}`);
      kaynak.onmessage = (m) => {
        const e = JSON.parse(m.data);
        if (e.event === "ui_dropped") {
          SDS.uyariKoy("atilan", { tur: "uyari", oncelik: 70, ne: `Tarayıcı yetişemedi: ${e.count} olay gösterilmedi.`, yap: "Ses ve kararlar etkilenmedi.", ayrinti: "" });
          return;
        }
        for (const fn of this.dinleyiciler) fn(e);
      };
      kaynak.addEventListener("saat", (m) => {
        this.saat = JSON.parse(m.data).t;
        this.saatAlindi = performance.now();
      });
      kaynak.onerror = () => SDS.uyariKoy("baglanti", { tur: "hata", oncelik: 5, ne: "Sunucuyla bağlantı koptu; yeniden bağlanılıyor.", yap: "python app.py çalışıyor mu bakın.", ayrinti: "" });
      kaynak.onopen = () => SDS.uyariKoy("baglanti", null);
    },
  };

  /* --- sekmeler ----------------------------------------------------------- */

  SDS.sekmeGoster = () => {
    const ad = (location.hash || "#canli").slice(1).split("/")[0];
    const deneyVar = !!(SDS.durumBilgisi && SDS.durumBilgisi.deney);
    // Deney açıkken yalnızca Deney ekranı: diğer sekmeler gizli (katılımcı görmesin)
    const gecerli = SDS.deneyKilit ? "deney" : ["canli", "oturumlar", "karsilastirma"].concat(deneyVar ? ["deney"] : []).includes(ad) ? ad : "canli";
    for (const b of document.querySelectorAll("[data-sekme]")) {
      b.hidden = b.dataset.sekme === "deney" ? !deneyVar : !!SDS.deneyKilit;
    }
    for (const b of document.querySelectorAll("[data-sekme]")) {
      b.setAttribute("aria-selected", b.dataset.sekme === gecerli ? "true" : "false");
      b.tabIndex = b.dataset.sekme === gecerli ? 0 : -1;
    }
    for (const s of document.querySelectorAll("[data-ekran]")) s.hidden = s.dataset.ekran !== gecerli;
    document.getElementById("kaynak").hidden = !(SDS.durumBilgisi && SDS.durumBilgisi.mod === "oynat" && gecerli === "canli");
    if (SDS.surenCiz) SDS.surenCiz();
    SDS.uyariCiz();
    // ekrandan çıkarken o ekranın sesi dursun: iki kayıt üst üste çalmasın
    for (const [ad2, e] of Object.entries(SDS.ekranlar)) if (ad2 !== gecerli && e.gizle) e.gizle();
    const ekran = SDS.ekranlar[gecerli];
    if (ekran && ekran.goster) ekran.goster();
  };

  document.addEventListener("DOMContentLoaded", async () => {
    const sekmeler = [...document.querySelectorAll("[data-sekme]")];
    sekmeler.forEach((b) => {
      b.addEventListener("click", () => { location.hash = b.dataset.sekme; });
      b.addEventListener("keydown", (e) => {  // sekmeler arasında ok tuşları
        const yon = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
        if (!yon) return;
        const gorunen = sekmeler.filter((x) => !x.hidden);
        const j = gorunen.indexOf(b);
        const hedef = gorunen[(j + yon + gorunen.length) % gorunen.length];
        hedef.focus();
        location.hash = hedef.dataset.sekme;
      });
    });
    try {
      SDS.durumBilgisi = await SDS.api("/api/durum");
      SDS.deneyKilit = !!(SDS.durumBilgisi.deney && SDS.durumBilgisi.deney.acik);
    } catch (hata) {
      SDS.uyariKoy("sunucu", { tur: "hata", oncelik: 1, ne: "Sunucuya ulaşılamadı.", yap: "python app.py'yi yeniden başlatın.", ayrinti: String(hata.message) });
      return;
    }
    for (const [ad, ekran] of Object.entries(SDS.ekranlar)) {
      if (ekran.kur) ekran.kur(document.getElementById(`ekran-${ad}`));
    }
    SDS.akis.baslat();
    window.addEventListener("hashchange", SDS.sekmeGoster);
    await document.fonts.ready;
    SDS.sekmeGoster();
  });
}
