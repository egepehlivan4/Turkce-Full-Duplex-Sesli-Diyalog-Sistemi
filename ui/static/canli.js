/* Canlı ekran: durum, başlat/bitir, yöntem, iki şeritli akan çizelge,
   altyazı, son karar kartı. Kayıttan oynatma modunda aynı ekran kullanılır. */
"use strict";

(() => {
  const PENCERE_SN = 30;
  const model = new SDS.OturumModeli();
  let kok, cizelge, durumEl, yontemSec, baslatBtn, bitirBtn, mesajKutu, saatEl, altyaziK, altyaziA, kartKutu, notEl;
  let durum = null, ciziliyor = false, oynatSes = null;

  function kur(el) {
    kok = el;
    durumEl = SDS.el("div", { sinif: "durum", "data-durum": "LISTEN", "aria-live": "polite" });
    yontemSec = SDS.el("select", { "aria-label": "Karar yöntemi" });
    baslatBtn = SDS.el("button", { sinif: "ana", metin: "Başlat", onclick: baslat });
    bitirBtn = SDS.el("button", { metin: "Bitir", onclick: bitir, disabled: true });
    saatEl = SDS.el("span", { sinif: "soluk" });
    notEl = SDS.el("span", { sinif: "etiket" });
    mesajKutu = SDS.el("div", { sinif: "ekran" });
    const kontrol = SDS.el("div", { sinif: "panel satir" },
      durumEl,
      SDS.el("label", { sinif: "satir" }, SDS.el("span", { metin: "Yöntem" }), yontemSec),
      baslatBtn, bitirBtn, SDS.el("span", { sinif: "yay" }), notEl, saatEl);
    const cizelgeKap = SDS.el("div");
    cizelge = new SDS.Cizelge(cizelgeKap, [{ id: "kullanici", ad: "Kullanıcı" }, { id: "asistan", ad: "Asistan" }]);
    altyaziK = SDS.el("div", { sinif: "metin", "aria-live": "polite" });
    altyaziA = SDS.el("div", { sinif: "metin asistan", "aria-live": "polite" });
    kartKutu = SDS.el("div");
    const alt = SDS.el("div", { sinif: "alt-izgara" },
      SDS.el("div", { sinif: "panel altyazi" },
        SDS.el("div", { sinif: "konusan", metin: "Kullanıcı" }), altyaziK,
        SDS.el("div", { sinif: "konusan", metin: "Asistan" }), altyaziA),
      SDS.el("div", { sinif: "panel kart" }, SDS.el("h2", { metin: "Son karar" }), kartKutu));
    kok.append(kontrol, mesajKutu, SDS.el("div", { sinif: "panel" }, cizelgeKap), alt);
    if (SDS.durumBilgisi.mod === "oynat") {
      oynatSes = SDS.el("audio", { preload: "auto" });
      oynatSes.src = SDS.sesAdresi(SDS.durumBilgisi.oynatilan);
      kok.append(oynatSes);
    }
    SDS.akis.dinleyiciler.push((e) => { model.uygula(e); if (e.event === "ui_error") yokla(); });
    durumGuncelle(SDS.durumBilgisi);
    setInterval(yokla, 1000);
    kartCiz();
  }

  async function yokla() {
    try { durumGuncelle(await SDS.api("/api/durum")); } catch (_) { /* bağlantı bandı söyler */ }
  }

  function durumGuncelle(d) {
    durum = d;
    if (yontemSec.options.length === 0) {
      for (const y of d.yontemler || []) {
        const bilgi = SDS.yontem(y.id);
        const etiket = `${bilgi.kod} · ${bilgi.ad}${y.hata ? " (model yok)" : ""}`;
        yontemSec.append(SDS.el("option", { value: y.id, metin: etiket, disabled: !!y.hata }));
      }
      const ilk = (d.yontemler || []).find((y) => y.id === d.varsayilan_yontem && !y.hata) || (d.yontemler || []).find((y) => !y.hata);
      if (ilk) yontemSec.value = ilk.id;
    } else {
      for (const opt of yontemSec.options) {
        const y = (d.yontemler || []).find((v) => v.id === opt.value);
        opt.disabled = !!(y && y.hata);
      }
    }
    const calisiyor = !!(d.oturum && d.oturum.calisiyor);
    const oynat = d.mod === "oynat";
    baslatBtn.textContent = oynat ? "Oynatmayı başlat" : "Başlat";
    baslatBtn.disabled = calisiyor || !d.hazir;
    bitirBtn.disabled = !calisiyor;
    yontemSec.disabled = calisiyor || oynat;
    if (oynat && d.oturum) yontemSec.value = d.oturum.yontem;
    if (d.model) notEl.textContent = `Model: ${d.model.klasor} · demo: tek konuşmacı${d.model.not ? " · " + d.model.not : ""}`;
    else notEl.textContent = "Sınıflandırıcı modeli yok";

    const mesajlar = [];
    if (d.yukleniyor) mesajlar.push(SDS.el("div", { sinif: "mesaj", role: "status" }, SDS.el("strong", { metin: "Hazırlanıyor: " }), d.yukleniyor));
    for (const m of d.mesajlar || []) {
      if (m.tur === "bilgi") continue;
      const kutu = SDS.mesaj(m.tur === "hata" ? "hata" : "uyari", m.baslik, m.metin);
      if (m.baslik.startsWith("Dil modeline")) kutu.append(" ", SDS.el("button", { metin: "Yeniden dene", onclick: yenidenDene }));
      mesajlar.push(kutu);
    }
    const modelsiz = (d.yontemler || []).filter((y) => y.hata);
    if (modelsiz.length) {  // seçili yöntem ne olursa olsun görünür
      const kodlar = modelsiz.map((y) => SDS.yontem(y.id).kod).join(", ");
      mesajlar.push(SDS.mesaj("uyari", `${kodlar} için model yok; bu yöntemler seçilemez.`, modelsiz[0].hata.metin));
    }
    mesajKutu.replaceChildren(...mesajlar);
    mesajKutu.hidden = mesajlar.length === 0;
  }

  async function baslat() {
    baslatBtn.disabled = true;
    try {
      const r = await SDS.api("/api/baslat", { yontem: yontemSec.value });
      if (oynatSes) {
        oynatSes.playbackRate = r.hiz || 1;
        oynatSes.currentTime = Math.max(0, (r.baslangic_s || 0) - (r.wav_epoch_offset_s || 0));  // WAV = oturum saati - ofset
        oynatSes.play().catch(() => {});
      }
    } catch (hata) {
      mesajKutu.hidden = false;
      mesajKutu.prepend(SDS.mesaj("hata", "Başlatılamadı.", hata.message));
    }
    yokla();
  }

  async function bitir() {
    bitirBtn.disabled = true;
    try { await SDS.api("/api/bitir", {}); } catch (hata) { mesajKutu.prepend(SDS.mesaj("hata", "Bitirilemedi.", hata.message)); }
    if (oynatSes) oynatSes.pause();
    yokla();
  }

  async function yenidenDene() {
    try { await SDS.api("/api/yeniden-dene", {}); } catch (_) { /* durum söyler */ }
    yokla();
  }

  function simdi() {
    const s = SDS.akis.simdi();
    return s != null ? s : model.son;
  }

  /* Oynatma: tarayıcıdaki ses kaydını sunucunun saatine yaklaştır. */
  function sesiHizala(t) {
    if (!oynatSes || oynatSes.paused || !model.meta || t == null) return;
    const hedef = t - (model.meta.wav_epoch_offset_s || 0);
    if (hedef >= 0 && Math.abs(oynatSes.currentTime - hedef) > 0.25) oynatSes.currentTime = hedef;
  }

  function kartCiz() {
    const k = model.sonKarar;
    const yontemId = model.meta ? model.meta.strategy : yontemSec.value;
    const bilgi = SDS.yontem(yontemId);
    if (!k) {
      kartKutu.replaceChildren(SDS.el("p", { sinif: "soluk", metin: `${bilgi.kod} · ${bilgi.ad}: asistan konuşurken gelen ilk sesle burada karar görünür.` }));
      return;
    }
    const satirlar = [];
    const karar = SDS.KARARLAR[k.decision] || k.decision;
    satirlar.push(SDS.el("p", { sinif: "karar-sonuc", metin: karar }),
      SDS.el("p", { sinif: "kucuk soluk", metin: `${bilgi.kod} · ${bilgi.ad} · ${SDS.sure(k.elapsed_s)}` }));
    const dl = SDS.el("dl");
    const ekle = (ad, deger) => dl.append(SDS.el("dt", { metin: ad }), SDS.el("dd", { metin: deger }));
    if (k.source === "pre_audio") ekle("Durum", "asistan sesi başlamadan: yanıt iptal edildi");
    const ayrinti = k.strategy_details;
    if (bilgi.olasilik && ayrinti) {
      const bloklar = SDS.el("div");
      for (const [sinif, ad] of Object.entries(SDS.SINIFLAR)) {
        const p = ayrinti[`p_${sinif}`];
        const cubuk = SDS.el("div", { sinif: "cubuk" + (sinif === "interruption" ? " soz" : "") });
        const dolu = SDS.el("div", { sinif: "dolu" });
        dolu.style.width = `${Math.round(100 * (p || 0))}%`;
        cubuk.append(dolu);
        if (sinif === "interruption" && ayrinti.threshold != null) {
          const esik = SDS.el("div", { sinif: "esik", title: "eşik" });
          esik.style.left = `${100 * ayrinti.threshold}%`;
          cubuk.append(esik);
        }
        bloklar.append(SDS.el("div", { sinif: "olasilik" }, SDS.el("span", { metin: ad }), cubuk,
          SDS.el("span", { sinif: "sayi", metin: p != null ? p.toFixed(2) : "–" })));
      }
      satirlar.push(bloklar);
      ekle("Eşik", `${ayrinti.threshold.toFixed(2)} (söz kesme ≥ eşik ise KES)`);
    } else if (k.source !== "pre_audio") {
      ekle("Olasılık", bilgi.id === "duration"
        ? `bu yöntem olasılık üretmez; sesli süre ${SDS.ms(k.voiced_ms)}, eşik ${SDS.ms(durum && durum.y2_esik_ms)}`
        : "bu yöntem olasılık üretmez; konuşma başlayınca keser");
    }
    const metin = k.pencere ? k.pencere.asr_text : null;
    ekle("Duyulan", metin ? `“${metin}”` : "karar anında metin yok");
    ekle("Gecikme", `${SDS.ms(k.decision_latency_ms)} (sesin başlangıcından karara)`);
    satirlar.push(dl);
    kartKutu.replaceChildren(...satirlar);
  }

  function ciz() {
    if (!kok || kok.hidden) return;
    const t = simdi();
    sesiHizala(SDS.akis.simdi());
    const t1 = Math.max(t, PENCERE_SN), t0 = t1 - PENCERE_SN;
    cizelge.ciz(model.ogeler(t), model.isaretler, t0, t1);
    const s = SDS.DURUMLAR[model.durum] || { ad: model.durum, simge: "" };
    durumEl.dataset.durum = model.durum;
    durumEl.textContent = `${s.simge} ${s.ad}`;
    saatEl.textContent = model.meta ? `Oturum ${SDS.sure(t)}${model.bitti ? " · bitti" : ""}` : "";
    altyaziK.textContent = model.altyazi.kullanici || "…";
    altyaziA.textContent = model.altyazi.asistan || "…";
    if (model.sonKarar !== kartCiz.son) { kartCiz.son = model.sonKarar; kartCiz(); }
  }

  function dongu() {
    if (!ciziliyor) return;
    ciz();
    setTimeout(() => requestAnimationFrame(dongu), 100);
  }

  SDS.ekranlar.canli = {
    kur,
    goster() { if (!ciziliyor) { ciziliyor = true; dongu(); } },
  };
})();
