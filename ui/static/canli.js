/* Canlı ekran (tasarım örneğinin "Canlı" sahnesi): durum, akan dalga (gerçek
   mikrofon ve hoparlör seviyesi), Başlat/Bitir, yöntem, konuşma metni, son
   karar. Kayıttan oynatma (--oynat) aynı ekranı kullanır. */
"use strict";

(() => {
  const ONCE_SN = 13, SONRA_SN = 1.6;  // örnekteki pencere: t-13 .. t+1.6
  const model = new SDS.OturumModeli();
  const seviye = new SDS.Seviye();
  let $, dalga, durum = null, oynatSes = null, oynatSeviye = null, oynatId = null, sonKarar, sonIptal, istekte = false, gecis = "";

  function kur() {
    $ = (id) => document.getElementById(id);
    dalga = new SDS.Dalga($("c1"), true);
    $("ana").addEventListener("click", () => istek(calisiyor() ? bitir : baslat));
    $("bastan").addEventListener("click", () => istek(async () => { await bitir(); await baslat({ bastan: true }); }));
    $("suren-bitir").addEventListener("click", () => istek(bitir));
    SDS.surenCiz = surenCiz;
    SDS.uyarilar.dugmeler["yeniden-dene"] = { ad: "Yeniden dene", calistir: yenidenDene };
    SDS.akis.dinleyiciler.push((e) => {
      if (e.event === "ui_seviye") { seviye.ekle(e); return; }
      if (e.event === "ui_reset") seviye.sifirla();
      model.uygula(e);
      if (e.event === "session_start" && oynatSeviye) seviye.doldur(e.wav_epoch_offset_s || 0, oynatSeviye);
      if (e.event === "ui_error" || e.event === "session_end") yokla();
    });
    durumGuncelle(SDS.durumBilgisi);
    setInterval(yokla, 1000);
    kararCiz(null);
    requestAnimationFrame(kare);
  }

  /* Yedek sunum: ses tarayıcıda WAV'dan; seviye WAV'ın iki kanalından. Başka
     kayıt seçilince yeniden hazırlanır. */
  async function oynatHazirla(id) {
    if (oynatId === id) return;
    oynatId = id;
    const t = SDS.oturumTarihi(id);
    $("kaynak-adi").textContent = `${t.gun} ${t.saat}`;
    if (oynatSes) { oynatSes.pause(); oynatSes.remove(); }
    oynatSes = oynatSeviye = null;
    try {
      const v = await SDS.api(`/api/seviye?oturum=${encodeURIComponent(id)}`);
      if (oynatId !== id) return;  // bu arada başka kayıt seçildi
      const ses = SDS.el("audio", { preload: "auto" });
      ses.src = SDS.sesAdresi(id);
      document.body.append(ses);
      oynatSes = ses; oynatSeviye = v;
      if (model.meta) seviye.doldur(model.meta.wav_epoch_offset_s || 0, v);
    } catch (_) { /* WAV yok: düz bloklar + "ses yok" (sunucu uyarısı da var) */ }
  }

  let yoklamaNo = 0;
  async function yokla() {
    const no = ++yoklamaNo;
    try {
      const d = await SDS.api("/api/durum");
      if (no === yoklamaNo) durumGuncelle(d);  // geç gelen eski yanıt yenisini ezmesin
    } catch (_) { /* bağlantı uyarısı akıştan gelir */ }
  }

  function calisiyor() { return !!(durum && durum.oturum && durum.oturum.calisiyor); }

  function durumGuncelle(d) {
    durum = d;
    SDS.uyarilar.sunucu = d.mesajlar || [];
    SDS.uyariCiz();
    const oynat = d.mod === "oynat", acik = calisiyor();
    if (oynat) oynatHazirla(d.oynatilan);
    // yöntem düğmeleri: modeli (oynatmada kaydı) olmayan seçilemez. Oturum sürerken basınca o yönteme geçilir.
    const kutu = $("yontem");
    if (!kutu.children.length) {
      for (const y of d.yontemler || []) {
        const b = SDS.el("button", { "data-id": y.id, "aria-pressed": "false", metin: SDS.yontemAdi(y.id),
          onclick: () => yontemSec(y.id) });
        kutu.append(b);
      }
      const ilk = (d.yontemler || []).find((y) => y.id === d.varsayilan_yontem && !y.hata) || (d.yontemler || []).find((y) => !y.hata);
      if (ilk) secYontem(ilk.id);
    }
    for (const b of kutu.children) {
      const y = (d.yontemler || []).find((v) => v.id === b.dataset.id);
      const modelsiz = !!(y && y.hata);
      b.classList.toggle("modelsiz", modelsiz);
      b.disabled = modelsiz || istekte;
      b.title = modelsiz ? (oynat ? "Bu yöntemle kayıt yok" : "Bu yöntemin modeli yok") : "";
      b.setAttribute("aria-label", SDS.yontemAdi(b.dataset.id) + (modelsiz ? (oynat ? " (kayıt yok, seçilemez)" : " (model yok, seçilemez)") : ""));
    }
    if (d.oturum && !istekte && (oynat || acik)) secYontem(d.oturum.yontem);
    // ana düğme
    const ana = $("ana");
    ana.textContent = acik ? (oynat ? "Duraklat" : "Bitir") : (oynat ? "Oynat" : "Başlat");
    ana.disabled = istekte || (!acik && !d.hazir);
    $("bastan").hidden = !oynat;
    $("bastan").disabled = istekte || !model.meta;
    surenCiz();
    // not: model
    const not = $("not");
    not.replaceChildren(...(d.model ? ["Demo modeli tek konuşmacıyla eğitildi.", SDS.el("br"), "Başarı ölçüsü değildir."]
      : ["Sınıflandırıcı modeli yok."]));
  }

  function secYontem(id) {
    SDS.seciliYontem = id;
    for (const x of $("yontem").children) x.setAttribute("aria-pressed", x.dataset.id === id ? "true" : "false");
  }

  /* Başka ekrandayken canlı oturum açık kalırsa üst satırda görünsün. */
  function surenCiz() {
    // deney açıkken gösterilmez: deney oturumunu yalnızca Deney ekranındaki araştırmacı denetimleri bitirir
    $("suren").hidden = !(durum && durum.mod === "canli" && calisiyor() && $("ekran-canli").hidden && !SDS.deneyKilit);
    $("suren-bitir").disabled = istekte;
  }

  /* Komutlar sırayla: biri sürerken düğmeler kapalı, sonunda durum yenilenir. */
  async function istek(is) {
    if (istekte) return;
    istekte = true;
    if (durum) durumGuncelle(durum);
    try {
      await is();
      SDS.uyariKoy("baslat", null);
    } catch (hata) {
      SDS.uyariKoy("baslat", { tur: "hata", oncelik: 12, ne: "İşlem tamamlanamadı.", yap: hata.message, ayrinti: "" });
    } finally {
      istekte = false;
      gecis = "";
      await yokla();
    }
  }

  async function bitir() {
    if (oynatSes) oynatSes.pause();
    else if (!gecis) gecis = "Oturum bitiriliyor";
    await SDS.api("/api/bitir", {});
  }

  async function baslat(ek = {}) {
    const r = await SDS.api("/api/baslat", { yontem: SDS.seciliYontem, ...ek });
    if (oynatSes) {
      oynatSes.playbackRate = r.hiz || 1;
      oynatSes.currentTime = Math.max(0, (r.baslangic_s || 0) - (r.wav_epoch_offset_s || 0));  // WAV = oturum saati - ofset
      oynatSes.play().catch(() => {});
    }
  }

  /* Canlı: oturum sürüyorsa bitirip yeni yöntemle hemen başlatır. Oynatma: o
     yöntemin kaydını açar; oynuyorsa yeni kaydı da oynatır. */
  function yontemSec(id) {
    if (istekte || !durum) return;
    const oynat = durum.mod === "oynat", acik = calisiyor();
    if (acik && durum.oturum.yontem === id) return;
    secYontem(id);
    if (!oynat && !acik) { kararCiz(model.sonKarar); return; }
    istek(async () => {
      if (oynat) {
        const r = await SDS.api("/api/kayit-sec", { yontem: id });
        await oynatHazirla(r.oturum);
        if (acik) await baslat();
      } else {
        gecis = `${SDS.yontem(id).kod} yöntemine geçiliyor`;
        await bitir();
        await baslat();
      }
    });
  }

  async function yenidenDene() {
    try { await SDS.api("/api/yeniden-dene", {}); } catch (_) { /* durum söyler */ }
    yokla();
  }

  function simdi() {
    if (!calisiyor() && SDS.akis.saat != null) return SDS.akis.saat;  // duraklatıldı: saat ilerlemesin
    const s = SDS.akis.simdi();
    return s != null ? s : model.son;
  }

  /* Oynatma: tarayıcıdaki ses kaydını sunucunun saatine yaklaştır. */
  function sesiHizala(t) {
    if (!oynatSes || oynatSes.paused || !model.meta || t == null) return;
    const hedef = t - (model.meta.wav_epoch_offset_s || 0);
    if (hedef >= 0 && Math.abs(oynatSes.currentTime - hedef) > 0.25) oynatSes.currentTime = hedef;
  }

  function oranCubugu(ray, oran, isaret, yazi, kes) {
    ray.className = "ray" + (kes ? " kes" : "");
    ray.querySelector("i").style.width = `${Math.max(0.8, Math.min(100, oran * 100))}%`;
    const u = ray.querySelector("u"), s = ray.querySelector("small");
    u.hidden = s.hidden = isaret == null;
    if (isaret != null) { u.style.left = s.style.left = `${Math.min(100, isaret * 100)}%`; s.textContent = yazi; }
  }

  function kararCiz(k) {
    if (!$) return;
    if (!k) {
      $("kb").textContent = "Henüz karar yok";
      $("kp").textContent = calisiyor() || model.meta ? "Asistan konuşurken ses çıkarın." : `${SDS.yontemAdi(SDS.seciliYontem)} ile başlatıp asistan konuşurken ses çıkarın.`;
      $("kol").hidden = true;
      return;
    }
    const a = SDS.kararAciklama(k, model.meta);
    $("kb").textContent = a.baslik;
    $("kp").textContent = a.aciklama;
    $("kol").hidden = false;
    const o1 = $("o1");
    if (a.olasilik) {  // Y3/Y5: söz kesme olasılığı ve eşik
      o1.hidden = false;
      $("o1ad").textContent = "Söz kesme olasılığı";
      $("o1v").textContent = SDS.tr(a.olasilik.p);
      oranCubugu($("o1r"), a.olasilik.p, a.olasilik.esik, `eşik ${SDS.tr(a.olasilik.esik)}`, a.tur === "kes");
    } else if (a.kural && a.kural.deger != null) {  // Y2: olasılık yok, kuralın nedeni
      o1.hidden = false;
      const olcek = Math.max(1200, a.kural.esik * 2);
      $("o1ad").textContent = "Ses süresi";
      $("o1v").textContent = `${Math.round(a.kural.deger)} ms`;
      oranCubugu($("o1r"), a.kural.deger / olcek, a.kural.esik / olcek, `eşik ${a.kural.esik} ms`, a.tur === "kes");
    } else o1.hidden = true;  // Y1 ve iptal: yalnızca açıklama
    $("o2").hidden = a.sure == null;
    if (a.sure != null) { $("o2v").textContent = SDS.ms(a.sure); oranCubugu($("o2r"), a.sure / 1000, 0.75, "hedef 750 ms", false); }
  }

  function yaz(t) {
    let bas, alt = "";
    const acik = calisiyor();
    if (gecis) { bas = "Bekleyin"; alt = gecis; }
    else if (durum && !durum.hazir && !acik) {
      if (durum.yukleniyor) { bas = "Hazırlanıyor"; alt = durum.yukleniyor; }
      else { bas = "Hazır değil"; alt = "Yukarıdaki sorun giderilince başlatılabilir."; }
    } else if (acik) {
      bas = SDS.DURUMLAR[model.durum] || model.durum;
      if (model.durum === "SPEAK" && model.kullaniciKonusuyor) alt = "ve aynı anda dinliyor";
    } else if (durum && durum.oturum && durum.oturum.duraklatildi) {
      bas = "Duraklatıldı"; alt = "Oynat'a basınca kaldığı yerden sürer.";
    } else if (model.bitti) {
      bas = "Bitti"; alt = durum && durum.mod === "oynat" ? "Kayıt sona erdi." : "Oturum kaydedildi.";
    } else if (durum) {
      bas = "Hazır"; alt = durum.mod === "oynat" ? "Oynat'a basın." : "Yöntem seçip Başlat'a basın.";
    } else bas = "Hazırlanıyor";
    if ($("durum").textContent !== bas) $("durum").textContent = bas;
    if ($("durumAlt").textContent !== alt) $("durumAlt").textContent = alt;
    $("saat").textContent = model.meta ? SDS.sa(t) : "";
    $("sk").textContent = model.altyazi.kullanici || "…";
    $("sa").textContent = model.altyazi.asistan || "…";
    if (model.sonKarar !== sonKarar) { sonKarar = model.sonKarar; kararCiz(sonKarar); }
    if (model.sonIptal !== sonIptal) {
      sonIptal = model.sonIptal;
      $("kiptal").hidden = !sonIptal;
      $("kiptal").textContent = sonIptal ? `${SDS.sa(sonIptal.elapsed_s)}: kullanıcı devam edince hazırladığı yanıtı iptal etti.` : "";
    }
  }

  function kare() {
    if (!$("ekran-canli").hidden) {
      const t = simdi();
      if (calisiyor()) sesiHizala(SDS.akis.simdi());
      dalga.ciz({ t0: t - ONCE_SN, t1: t + SONRA_SN, simdi: t, model, seviye,
        sesYok: durum && durum.mod === "oynat" && !oynatSeviye });
      yaz(t);
    }
    requestAnimationFrame(kare);
  }

  SDS.ekranlar.canli = {
    kur,
    gizle() { if (durum && durum.mod === "oynat" && calisiyor()) istek(bitir); },  // kayıt duraklar; canlı oturum sürer
    get canliSuruyor() { return !!durum && durum.mod === "canli" && calisiyor(); },
  };
})();
