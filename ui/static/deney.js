/* Deney ekranı (python app.py --deney). Katılımcıya yalnızca büyük durum
   yazısı, senaryo kartı ve ilerleme görünür: dalga, karar ve yöntem adı YOK
   (sunucu da göndermez). Deney açıkken diğer sekmeler gizli ve API'leri
   kapalıdır. Araştırmacı denetimleri alttaki "Araştırmacı" bölümündedir.
   Sayfa yenilenirse ya da kapanıp açılırsa durum sunucudan geri gelir. */
"use strict";

(() => {
  const DURUM = { LISTEN: "Dinliyor", THINKING: "Düşünüyor", SPEAK: "Konuşuyor" };
  let $, d = null, istekte = false, mikOk = false, onamIzi = false, cizilen = "";

  function kur() {
    $ = (id) => document.getElementById(id);
    if (!SDS.durumBilgisi.deney) return;  // deney modu değil
    SDS.akis.dinleyiciler.push((e) => {
      if (!d || !d.acik) return;
      if (e.event === "deney_kart") { if (d.oturum) d.oturum.kart = e.kart; kartCiz(); }
      else if (e.event === "deney_durum") { if (d.oturum) d.oturum.durum = e.durum; basCiz(); }
      else if (e.event === "deney_serbest") { if (d.oturum) d.oturum.serbest = true; basCiz(); }
      else if (e.event === "deney_bitti") yokla();
    });
    yokla();
    setInterval(yokla, 700);
    setInterval(() => { if (d && d.oturum && d.oturum.calisiyor && d.oturum.kalan_s > 0) { d.oturum.kalan_s = Math.max(0, d.oturum.kalan_s - 0.25); basCiz(); } }, 250);
  }

  async function yokla() {
    try { guncelle(await SDS.api("/api/deney")); } catch (_) { /* bağlantı uyarısı akıştan gelir */ }
  }

  function guncelle(yeni) {
    const kilit = !!yeni.acik;
    d = yeni;
    if (kilit !== !!SDS.deneyKilit) {  // açılınca/kapanınca sekmeleri yeniden düzenle
      SDS.deneyKilit = kilit;
      if (kilit) location.hash = "deney";
      SDS.sekmeGoster();
    }
    ciz();
  }

  async function istek(yol, govde = {}) {
    if (istekte) return null;
    istekte = true;
    ciz(true);
    try {
      const r = await SDS.api(yol, govde);
      SDS.uyariKoy("deney", null);
      return r;
    } catch (hata) {
      SDS.uyariKoy("deney", { tur: "hata", oncelik: 8, ne: "İşlem yapılamadı.", yap: hata.message, ayrinti: "" });
      return null;
    } finally {
      istekte = false;
      await yokla();
    }
  }

  const dugme = (metin, yol, govde, sinif = "ana", ek = {}) =>
    SDS.el("button", { sinif, disabled: istekte, onclick: () => istek(yol, govde), ...ek }, metin);
  // Kapatınca diğer ekranlar açılır: yalnızca araştırmacı (kasa parolası) kapatır.
  function kapatDugmesi(metin) {
    const giris = SDS.el("input", { type: "password", id: "dKapatParola", autocomplete: "off",
      placeholder: "araştırmacı: kasa parolası", "aria-label": "Kasa parolası" });
    const b = SDS.el("button", { sinif: "ikincil", disabled: istekte,
      onclick: () => istek("/api/deney/kapat", { parola: giris.value }) }, metin);
    return SDS.el("span", { sinif: "kapat-parola" }, giris, b);
  }

  function ilerlemeCiz() {
    const ol = $("dIlerleme");
    if (!d.acik) { ol.replaceChildren(); return; }
    ol.replaceChildren(...d.adimlar.map((a) => SDS.el("li", {
      sinif: `${a.durum}${a.ad === d.adim ? " simdi" : ""}`, "aria-current": a.ad === d.adim ? "step" : false,
    }, a.baslik, a.durum === "atlandi" ? SDS.el("small", { metin: " (eksik)" }) : null)));
  }

  function basCiz() {
    if (!d) return;
    const o = d.oturum;
    let bas = "Deney", alt = "", kalan = "";
    if (!d.acik) { bas = "Deney"; alt = "Katılımcı kodunu girip açın."; }
    else if (!d.adim) { bas = "Teşekkürler"; alt = "Deney bitti."; }
    else if (o && o.calisiyor) {
      bas = DURUM[o.durum] || "Dinliyor";
      alt = o.serbest ? "Şimdi kartsız, istediğiniz gibi konuşun." : "Kart çıkınca yazan anda tepki verin.";
      kalan = o.kalan_s != null ? SDS.sa(o.kalan_s) : "";
    } else {
      bas = { onam: "Hoş geldiniz", ses_kontrolu: "Ses kontrolü", alistirma: "Alıştırma", A: "Birinci konuşma",
        mola: "Mola", B: "İkinci konuşma", bitis: "Bitiş" }[d.adim];
      alt = `Adım ${d.ilerleme.sira} / ${d.ilerleme.toplam}`;
    }
    if ($("dDurum").textContent !== bas) $("dDurum").textContent = bas;
    if ($("dAlt").textContent !== alt) $("dAlt").textContent = alt;
    $("dKalan").textContent = kalan;
  }

  function kartCiz() {
    const k = d && d.acik && d.oturum && d.oturum.calisiyor ? d.oturum.kart : null;
    $("dKart").hidden = !k;
    if (k) { $("dKartNe").textContent = k.ne; $("dKartYap").textContent = k.yap; }
  }

  /* Gövde ve düğmeler yalnızca durum değişince yeniden kurulur (odak kaybolmasın). */
  function ciz(zorla = false) {
    if (!$ || !d) return;
    basCiz();
    kartCiz();
    ilerlemeCiz();
    const o = d.oturum || {};
    const imza = JSON.stringify([d.acik, d.adim, d.kod, o.calisiyor, d.adimlar && d.adimlar.map((a) => a.durum), d.kayitli, istekte, mikOk, onamIzi, d.hazir]);
    if (!zorla && imza === cizilen) return;
    cizilen = imza;
    const govde = [], kumanda = [], arac = [];
    if (!d.acik) {
      girisCiz(govde, kumanda);
      // kayıtlı kodlar katılımcının gördüğü ana alanda değil, kapalı araştırmacı panelinde
      if (d.kayitli.length) arac.push(SDS.el("p", { sinif: "not-kucuk" }, "Kayıtlı kodlar (kaldığı yerden devam için aynı kodu girin): ", d.kayitli.join(", ")));
    }
    else if (!d.adim) {
      govde.push(SDS.el("p", { sinif: "buyuk", metin: "Katıldığınız için teşekkür ederiz." }));
      arac.push(kapatDugmesi("Deneyi kapat"));
    } else adimCiz(govde, kumanda, arac);
    $("dGovde").replaceChildren(...govde);
    $("dKumanda").replaceChildren(...kumanda);
    $("dArac").replaceChildren(...arac);
    $("dArastirmaci").hidden = !d.acik && !arac.length;
  }

  function girisCiz(govde, kumanda) {
    const kod = SDS.el("input", { id: "dKod", autocomplete: "off", spellcheck: "false", maxlength: "4", placeholder: "K01", "aria-describedby": "dKodNot" });
    const mod = SDS.el("div", { sinif: "secim koyu", role: "radiogroup", "aria-label": "Mod" });
    let secili = d.etik_onay_var ? "katilimci" : "ekip";
    const modlar = [["katilimci", "Katılımcı"], ["ekip", "Ekip denemesi"]];
    const ciz2 = () => { for (const b of mod.children) b.setAttribute("aria-checked", b.dataset.m === secili ? "true" : "false"); };
    for (const [m, ad] of modlar) {
      mod.append(SDS.el("button", { role: "radio", "data-m": m, disabled: m === "katilimci" && !d.etik_onay_var,
        onclick: () => { secili = m; ciz2(); } }, ad));
    }
    ciz2();
    const ac = () => istek("/api/deney/ac", { kod: kod.value.trim().toUpperCase(), mod: secili });
    kod.addEventListener("keydown", (e) => { if (e.key === "Enter") ac(); });
    govde.push(SDS.el("div", { sinif: "giris" },
      SDS.el("label", { for: "dKod" }, "Katılımcı kodu"), kod,
      SDS.el("p", { id: "dKodNot", sinif: "not-kucuk", metin: "Yalnızca kod: katılımcı K01, ekip denemesi E01. Ad yazmayın." }),
      SDS.el("span", { sinif: "etiket" }, "Mod"), mod,
      SDS.el("p", { sinif: d.etik_onay_var ? "not-kucuk" : "not-kucuk uyar" },
        d.etik_onay_var ? "Etik kurul onay bilgisi girildi." : "Etik kurul onay bilgisi girilmedi (ETHICS_APPROVAL): katılımcı modu kapalı, yalnızca ekip denemesi."),
      SDS.el("p", { sinif: "not-kucuk uyar", metin: d.kasa_uyarisi })));
    kumanda.push(SDS.el("button", { sinif: "ana", disabled: istekte || !d.hazir, onclick: ac }, d.hazir ? "Aç" : "Hazırlanıyor…"));
  }

  function adimCiz(govde, kumanda, arac) {
    const a = d.adim, o = d.oturum || {}, adim = d.adimlar.find((x) => x.ad === a);
    if (a === "onam") {
      const kutu = SDS.el("input", { type: "checkbox", id: "dOnam", checked: onamIzi, onchange: (e) => { onamIzi = e.target.checked; ciz(); } });
      govde.push(SDS.el("div", { sinif: "metin" }, ...d.bilgilendirme.split("\n").map((s) => s + " ")),
        SDS.el("label", { sinif: "onay", for: "dOnam" }, kutu, " Bilgilendirme metnini okudum, katılmayı kabul ediyorum."));
      kumanda.push(dugme("Devam", "/api/deney/onam", { onay: true }, "ana", { disabled: istekte || !onamIzi }));
    } else if (a === "ses_kontrolu") {
      const sonuc = SDS.el("p", { sinif: "metin", id: "dMik", "aria-live": "polite" }, mikOk ? "Sesiniz geliyor." : "Önce sesi dinleyin, sonra mikrofonu deneyip birkaç kelime söyleyin.");
      govde.push(sonuc);
      kumanda.push(
        SDS.el("button", { sinif: "ikincil", disabled: istekte, onclick: () => istek("/api/deney/ses-test", { tur: "hoparlor" }) }, "Sesi dinle"),
        SDS.el("button", { sinif: "ikincil", disabled: istekte, onclick: async () => {
          sonuc.textContent = "Dinliyorum: 2 saniye konuşun…";
          const r = await istek("/api/deney/ses-test", { tur: "mikrofon" });
          mikOk = !!(r && r.tamam);
          ciz(true);
          if (r && !r.tamam) $("dMik").textContent = r.neden;
        } }, "Mikrofonu dene"),
        dugme("Devam", "/api/deney/ses-tamam", {}, "ana", { disabled: istekte || !mikOk }));
      arac.push(dugme("Mikrofon denemesini atla", "/api/deney/ses-tamam", {}, "ikincil"));
    } else if (a === "mola" || a === "bitis") {
      govde.push(SDS.el("p", { sinif: "buyuk", metin: a === "mola" ? "Kısa bir mola verin. Hazır olunca Devam'a basın." : "Bitti. Teşekkürler!" }));
      kumanda.push(dugme(a === "mola" ? "Devam" : "Bitir", "/api/deney/devam", {}));
    } else if (o.calisiyor) {  // konuşma sürüyor: yalnızca durum + kart
      arac.push(dugme("Erken bitir (tamam say)", "/api/deney/bitir", {}, "ikincil"),
        dugme("Yarıda kes (eksik)", "/api/deney/kes", {}, "ikincil"));
    } else if (adim.durum === "yarim") {
      govde.push(SDS.el("p", { sinif: "buyuk", metin: "Bu konuşma yarıda kaldı." }),
        SDS.el("p", { sinif: "metin", metin: "Adımı yeniden yapabilir ya da eksik bırakıp sonraki adıma geçebilirsiniz." }));
      kumanda.push(dugme("Yeniden yap", "/api/deney/yeniden", {}), dugme("Eksik bırak, geç", "/api/deney/atla", {}, "ikincil"));
    } else {  // konuşma başlamadı: senaryo
      govde.push(SDS.el("div", { sinif: "senaryo" }, SDS.el("h2", { metin: d.senaryo.baslik }), SDS.el("p", { metin: d.senaryo.metin }),
        SDS.el("p", { sinif: "not-kucuk", metin: a === "alistirma" ? "Alıştırma: kartları tanıyın. Kart çıkınca yazan anda tepki verin." : "Kartlar ne söyleyeceğinizi değil, ne zaman tepki vereceğinizi gösterir. Sonda kartsız serbest konuşma var." })));
      kumanda.push(dugme("Başla", "/api/deney/baslat", {}));
    }
    if (!o.calisiyor) arac.push(kapatDugmesi("Deneyi kapat (sonra aynı kodla devam)"));
    arac.push(SDS.el("p", { sinif: "not-kucuk", metin: `Kod ${d.kod} · ${d.mod === "ekip" ? "ekip denemesi" : "katılımcı"}` }));
  }

  SDS.ekranlar.deney = { kur, goster() { ciz(true); } };
})();
