/* Karşılaştırma (tasarım örneğinin matrisi): her kayıtta aynı seslere
   yöntemlerin kararları; kırmızı yalnızca yanlış karar. Altında tüm kayıtlar
   birlikte: x/n ve (ikincil, küçük) araçların yazdığı %95 güven aralığı. Veri
   uyarısı bir kez. Oranlar yeniden hesaplanmaz; matristeki x/4 sayımları
   yalnızca o kaydın hücrelerinin sayımıdır. */
"use strict";

(() => {
  const SATIRLAR = [  // [sütun adı (compare çıktısı), kod, açıklama, canlı yöntem id]
    ["Y1", "Y1", () => "Yalnızca VAD", "vad_only"],
    ["Y2 sabit", "Y2", (e) => `Süre eşiği, ${e || 600} ms`, "duration"],
    ["Y2 öğrenilen", "Y2", (e) => `Süre eşiği, öğrenilen ${e || "?"} ms`, null],
    ["Y3", "Y3", () => "Ses ve kelime", "acoustic"],
    ["Y4", "Y4", () => "Dil modeli hakemi", null],
    ["Y5", "Y5", () => "Bağlam dahil", "context"],
  ];
  const GRUPLAR = [
    ["backchannel", "Geri bildirim", "asistan devam etmeliydi"],
    ["other", "Diğer", "asistan devam etmeliydi"],
    ["interruption", "Söz kesme", "asistan susmalıydı"],
  ];
  let $, liste = [], degerlendirme = null, veri = null, pencere = 750, yuklendi = false;

  function kur() { $ = (id) => document.getElementById(id); }

  async function listele() {
    let l;
    try { l = await SDS.api("/api/karsilastirmalar"); } catch (h) {
      $("kh").textContent = "Karşılaştırma alınamadı";
      SDS.uyariKoy("kars", { tur: "hata", oncelik: 30, ne: "Karşılaştırma alınamadı.", yap: "Sayfayı yenileyin.", ayrinti: h.message });
      return;
    }
    SDS.uyariKoy("kars", null);
    liste = l.karsilastirmalar;
    degerlendirme = l.degerlendirme;
    if (!liste.length) {
      $("kh").textContent = "Henüz karşılaştırma yok";
      $("kn").textContent = "Önce terminalde: python tools/train_and_compare.py";
      return;
    }
    await yukle(liste[liste.length - 1].id);  // en yeni model sonda
  }

  async function yukle(id) {
    try { veri = await SDS.api(`/api/karsilastirma?id=${encodeURIComponent(id)}`); } catch (h) {
      SDS.uyariKoy("kars", { tur: "hata", oncelik: 30, ne: "Karşılaştırma açılamadı.", yap: "Başka bir model seçin.", ayrinti: h.message });
      return;
    }
    ciz();
  }

  const esikY2 = (ad) => { const r = veri.olcumler.find((o) => o.yontem === ad && o.pencere === pencere && o.esik_y2); return r ? r.esik_y2 : null; };
  const secim = (etiket, secenekler, secili, sec) => [SDS.el("span", { metin: etiket }),
    SDS.el("div", { sinif: "secim", role: "group", "aria-label": etiket }, ...secenekler.map(([deger, ad]) =>
      SDS.el("button", { "aria-pressed": deger === secili ? "true" : "false", metin: ad, onclick: () => sec(deger) })))];

  function ciz() {
    const w = pencere;
    const satirlar = SATIRLAR.filter(([ad]) => veri.yontemler.includes(ad));
    const ornekler = veri.ornekler.filter((o) => o.pencereler[w]);
    const oturumlar = [...new Set(ornekler.map((o) => o.oturum))];
    const kodlar = new Set(satirlar.map((s) => s[1]));
    const tarih = (id) => { const t = SDS.oturumTarihi(id); return `${t.gun} ${t.saat}`; };
    $("kh").textContent = oturumlar.length > 1
      ? `${SDS.sayiYazi(oturumlar.length)[0].toLocaleUpperCase("tr")}${SDS.sayiYazi(oturumlar.length).slice(1)} kayıtta ${ornekler.length} sese ${SDS.sayiYazi(kodlar.size)} yöntem ne yaptı?`
      : `Aynı ${SDS.sayiYazi(ornekler.length)} sese ${SDS.sayiYazi(kodlar.size)} yöntem ne yaptı?`;
    $("kn").textContent = `${oturumlar.map(tarih).join(" ve ")} ${oturumlar.length > 1 ? "kayıtları" : "kaydı"}, ${w} ms penceresi. ` +
      "Tek konuşmacı ve az örnek var; bu tablo yalnızca sistemi denemek için, başarı ölçüsü değildir.";
    $("secimler").replaceChildren(
      ...secim("Pencere", [300, 500, 750].map((x) => [x, `${x} ms`]), w, (x) => { pencere = x; ciz(); }),
      ...(liste.length > 1 ? secim("Model", liste.map((k) => [k.id, k.id.split("__")[0]]), veri.id, yukle) : []));

    const govde = [];
    for (const oturum of oturumlar) {
      const os = ornekler.filter((o) => o.oturum === oturum);
      const gruplar = GRUPLAR.map(([id, ad, alt]) => ({ id, ad, alt, os: os.filter((o) => o.etiket === id).sort((a, b) => a.utt - b.utt) })).filter((g) => g.os.length);
      const sutunlar = gruplar.flatMap((g) => g.os);
      const ust = SDS.el("tr", { sinif: "grup" }, SDS.el("th", { sinif: "ilk" }));
      const soz = SDS.el("tr", { sinif: "soz" }, SDS.el("th"));
      gruplar.forEach((g, i) => {
        if (i) { ust.append(SDS.el("th", { sinif: "ara" })); soz.append(SDS.el("th")); }
        ust.append(SDS.el("th", { colspan: String(g.os.length), scope: "colgroup" }, g.ad, SDS.el("small", { metin: g.alt })));
        for (const o of g.os) soz.append(SDS.el("th", { scope: "col", metin: o.pencereler[w].metin ? `“${o.pencereler[w].metin.replace(/[.?!]+$/, "")}”` : "metin yok" }));
      });
      ust.append(SDS.el("th", { sinif: "ara" }), SDS.el("th", { sinif: "top-bas" }, "Yanlış", SDS.el("br"), "susma"),
        SDS.el("th", { sinif: "top-bas" }, "Söz kesmeyi", SDS.el("br"), "yakalama"));
      soz.append(SDS.el("th"), SDS.el("th"), SDS.el("th"));
      const govdeSatirlar = satirlar.map(([ad, kod, aciklama, canliId]) => {
        const tr = SDS.el("tr", { sinif: canliId && canliId === SDS.seciliYontem ? "one" : "" },
          SDS.el("th", { scope: "row" }, kod, SDS.el("small", { metin: aciklama(esikY2(ad)) + (canliId && canliId === SDS.seciliYontem ? ", canlıda seçili" : "") })));
        let ys = 0, yn = 0, ks = 0, kn = 0;
        gruplar.forEach((g, i) => {
          if (i) tr.append(SDS.el("td", { sinif: "ara" }));
          for (const o of g.os) {
            const k = o.pencereler[w].kararlar[ad];
            if (!k) { tr.append(SDS.el("td", {}, SDS.el("span", { metin: "–", title: ad === "Y4" ? "Y4 yalnızca 750 ms'de" : "" }))); continue; }
            const { sustu, sayim, yanlis } = SDS.kararHucresi(k, o.etiket);  // "other" sayılmaz (compare_methods)
            if (sayim === "yakalama") { kn++; if (sustu) ks++; } else if (sayim === "yanlis_susma") { yn++; if (sustu) ys++; }
            tr.append(SDS.el("td", { sinif: yanlis ? "y" : "" }, SDS.el("span", { metin: sustu ? "Sustu" : "Devam", "aria-label": (sustu ? "Sustu" : "Devam") + (yanlis ? ", yanlış" : ", doğru") })));
          }
        });
        tr.append(SDS.el("td", { sinif: "ara" }), SDS.el("td", { sinif: "top", metin: yn ? `${ys}/${yn}` : "–" }), SDS.el("td", { sinif: "top", metin: kn ? `${ks}/${kn}` : "–" }));
        return tr;
      });
      const genislik = Math.max(4, (100 - 17 - 18 - 4) / Math.max(1, sutunlar.length));
      const cg = SDS.el("colgroup", {}, SDS.el("col", { sinif: "c-ad" }));
      gruplar.forEach((g, i) => { if (i) cg.append(SDS.el("col", { sinif: "c-ara" })); for (let j = 0; j < g.os.length; j++) { const c = SDS.el("col"); c.style.width = `${genislik}%`; cg.append(c); } });
      cg.append(SDS.el("col", { sinif: "c-ara" }), SDS.el("col", { sinif: "c-top" }), SDS.el("col", { sinif: "c-top" }));
      if (oturumlar.length > 1) govde.push(SDS.el("h3", { metin: `${tarih(oturum)} kaydı` }));
      govde.push(SDS.el("table", { sinif: "mat" }, cg, SDS.el("thead", {}, ust, soz), SDS.el("tbody", {}, ...govdeSatirlar)));
    }
    govde.push(SDS.el("p", { sinif: "acik-not" }, SDS.el("b", { metin: "Kırmızı" }),
      "yanlış karar. Tırnak içindekiler tanıma sisteminin karar anında duyduğu metindir." + (w !== 750 && veri.yontemler.includes("Y4") ? " Y4 yalnızca 750 ms penceresinde çalışır." : "")));
    govde.push(...ozet(satirlar, w), ...tekrar(w), kaynakca());
    $("kgovde").replaceChildren(...govde);
  }

  /* x/n büyük; araçların yazdığı %95 güven aralığı altında küçük (ikincil) */
  const oranHucre = (r) => (r ? SDS.el("td", {}, `${r.x}/${r.n}`, SDS.el("small", { metin: `%95 GA %${Math.round(100 * r.lo)}–${Math.round(100 * r.hi)}` })) : SDS.el("td", { metin: "–" }));

  function ozet(satirlar, w) {
    const olcumler = veri.olcumler.filter((o) => o.pencere === w);
    if (!olcumler.length) return [];
    const n = olcumler[0].n;
    return [SDS.el("h3", { metin: `Tüm kayıtlar birlikte (${n} ses)` }),
      SDS.el("table", { sinif: "ozet" },
        SDS.el("thead", {}, SDS.el("tr", {}, ...["Yöntem", "Yanlış susma", "Söz kesmeyi yakalama", "Soru sonrası yanlış susma", "Karar süresi (medyan)"].map((b) => SDS.el("th", { scope: "col", metin: b })))),
        SDS.el("tbody", {}, ...satirlar.map(([ad, kod, aciklama]) => {
          const r = olcumler.find((o) => o.yontem === ad);
          if (!r) return null;
          return SDS.el("tr", {}, SDS.el("th", { scope: "row" }, kod, SDS.el("small", { metin: aciklama(r.esik_y2) })),
            oranHucre(r.false_stop), oranHucre(r.catch), oranHucre(r.q_false_stop), SDS.el("td", { metin: SDS.ms(r.gecikme_medyan) }));
        })))];
  }

  function tekrar(w) {
    const satirlar = (degerlendirme ? degerlendirme.satirlar : []).filter((r) => r.alt_kume === "all" && r.pencere === w);
    if (!satirlar.length) return [];
    const ad = { vad_only: () => ["Y1", "Yalnızca VAD"], duration: (r) => ["Y2", `Süre eşiği, ${r.esik_ms == null ? "?" : r.esik_ms} ms`] };
    const adi = (r) => (ad[r.strateji] ? ad[r.strateji](r) : [r.strateji, ""]);  // eşik araç çıktısından (evaluation.csv)
    return [SDS.el("h3", { metin: "Gerçek VAD ile çevrimdışı tekrar" }),
      SDS.el("table", { sinif: "ozet" },
        SDS.el("thead", {}, SDS.el("tr", {}, ...["Yöntem", "Ses", "Yanlış susma", "Söz kesmeyi yakalama", "Karar süresi (medyan)"].map((b) => SDS.el("th", { scope: "col", metin: b })))),
        SDS.el("tbody", {}, ...satirlar.map((r) => SDS.el("tr", {},
          SDS.el("th", { scope: "row" }, adi(r)[0], SDS.el("small", { metin: adi(r)[1] })),
          SDS.el("td", { metin: `${r.n}${r.kesilmis ? ` (${r.kesilmis} kesilmiş)` : ""}` }),
          oranHucre(r.false_stop), oranHucre(r.catch), SDS.el("td", { metin: SDS.ms(r.gecikme_medyan) })))))];
  }

  function kaynakca() {
    const satirlar = veri.bilgi.filter((s) => /^Model|^Eşik/.test(s));
    return SDS.el("div", { sinif: "kaynakca" },
      ...satirlar.map((s) => SDS.el("p", { metin: s })),
      SDS.el("p", { metin: "Kaynak: tools/compare_methods.py ve tools/evaluate.py çıktıları; güven aralıkları Wilson." }));
  }

  SDS.ekranlar.karsilastirma = {
    kur,
    goster() { if (!yuklendi) { yuklendi = true; listele(); } else if (veri) ciz(); },
  };
})();
