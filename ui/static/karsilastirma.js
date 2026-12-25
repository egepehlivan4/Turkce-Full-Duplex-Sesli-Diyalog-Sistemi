/* Karşılaştırma: aynı kayıtta yöntemlerin kararları alt alta; ölçümler x/n ve
   %95 güven aralığıyla (araçların yazdığı değerler, yeniden hesap yok).
   Her tabloda veri uyarısı. */
"use strict";

(() => {
  const ADLAR = {
    "Y1": "Y1 · Yalnızca VAD", "Y2 öğrenilen": "Y2 · Süre eşiği (öğrenilen)", "Y2 sabit": "Y2 · Süre eşiği (sabit)",
    "Y3": "Y3 · Bağlamsız sınıflandırıcı", "Y5": "Y5 · Bağlama duyarlı sınıflandırıcı", "Y4": "Y4 · LLM hakemi (çevrimdışı)",
  };
  const STRATEJI = { vad_only: "Y1 · Yalnızca VAD", duration: "Y2 · Süre eşiği" };
  const DOGRU_KARAR = { interruption: "INTERRUPT", backchannel: "IGNORE", other: "IGNORE" };
  let secim, pencereSec, oturumSec, bilgiKutu, olcumKutu, kararKutu, degerKutu;
  let veri = null, yuklendi = false;

  function kur(el) {
    secim = SDS.el("select", { "aria-label": "Karşılaştırma", onchange: () => yukle(secim.value) });
    pencereSec = SDS.el("select", { "aria-label": "Karar penceresi", onchange: ciz });
    for (const w of [300, 500, 750]) pencereSec.append(SDS.el("option", { value: String(w), metin: `${w} ms` }));
    pencereSec.value = "750";
    oturumSec = SDS.el("select", { "aria-label": "Oturum", onchange: ciz });
    bilgiKutu = SDS.el("div");
    olcumKutu = SDS.el("div");
    kararKutu = SDS.el("div");
    degerKutu = SDS.el("div");
    el.append(
      SDS.el("div", { sinif: "panel satir" },
        SDS.el("label", { sinif: "satir" }, SDS.el("span", { metin: "Karşılaştırma" }), secim),
        SDS.el("label", { sinif: "satir" }, SDS.el("span", { metin: "Karar penceresi" }), pencereSec),
        SDS.el("label", { sinif: "satir" }, SDS.el("span", { metin: "Oturum" }), oturumSec)),
      SDS.el("div", { sinif: "panel" }, bilgiKutu),
      SDS.el("div", { sinif: "panel" }, SDS.el("h2", { metin: "Aynı kayıtta yöntemlerin kararları" }), kararKutu),
      SDS.el("div", { sinif: "panel" }, SDS.el("h2", { metin: "Ölçümler" }), olcumKutu),
      SDS.el("div", { sinif: "panel" }, SDS.el("h2", { metin: "Çevrimdışı tekrar (evaluate): Y1 ve Y2" }), degerKutu));
  }

  async function listele() {
    let l;
    try { l = await SDS.api("/api/karsilastirmalar"); } catch (h) { bilgiKutu.replaceChildren(SDS.mesaj("hata", "Karşılaştırmalar alınamadı.", h.message)); return; }
    degerlendirme(l.degerlendirme);
    if (!l.karsilastirmalar.length) {
      bilgiKutu.replaceChildren(SDS.mesaj("uyari", "Karşılaştırma yok.", "Önce: python tools/train_and_compare.py (ya da compare_methods)."));
      return;
    }
    secim.replaceChildren(...l.karsilastirmalar.map((k) => SDS.el("option", { value: k.id, metin: k.id })));
    secim.value = l.karsilastirmalar[l.karsilastirmalar.length - 1].id;  // en yeni model (demo2) sonda
    await yukle(secim.value);
  }

  async function yukle(id) {
    try { veri = await SDS.api(`/api/karsilastirma?id=${encodeURIComponent(id)}`); } catch (h) { bilgiKutu.replaceChildren(SDS.mesaj("hata", "Karşılaştırma açılamadı.", h.message)); return; }
    const oturumlar = [...new Set(veri.ornekler.map((o) => o.oturum))];
    oturumSec.replaceChildren(...oturumlar.map((o) => SDS.el("option", { value: o, metin: o })));
    bilgiKutu.replaceChildren(SDS.el("h2", { metin: veri.bilgi[0] || veri.id }),
      ...veri.bilgi.slice(1).map((s) => SDS.el("p", { sinif: "kucuk", metin: s })));
    ciz();
  }

  /* x/n (oran) üstte, %95 güven aralığı altta: 1280 genişlikte satır kırılmasın */
  function oranHucre(r) {
    if (!r) return SDS.el("td", { metin: "–" });
    const y = (v) => `%${Math.round(100 * v)}`;
    return SDS.el("td", {}, SDS.el("div", { sinif: "oran", metin: `${r.x}/${r.n} (${y(r.x / r.n)})` }),
      SDS.el("div", { sinif: "kucuk soluk", metin: `GA ${y(r.lo)}–${y(r.hi)}` }));
  }

  function uyari() { return SDS.mesaj("uyari", "Veri uyarısı.", veri ? veri.uyari : ""); }

  function ciz() {
    if (!veri) return;
    const w = Number(pencereSec.value);
    kararTablosu(w);
    olcumTablosu(w);
  }

  function kararTablosu(w) {
    const ornekler = veri.ornekler.filter((o) => o.oturum === oturumSec.value && o.pencereler[w]);
    const ust = SDS.el("tr", {}, SDS.el("th", { metin: "Konuşma" }),
      ...ornekler.map((o) => SDS.el("th", { metin: `#${o.utt}` })));
    const etiket = SDS.el("tr", { sinif: "etiket-satiri" }, SDS.el("th", { metin: "Etiket (doğru cevap)" }),
      ...ornekler.map((o) => SDS.el("td", { metin: SDS.SINIFLAR[o.etiket] || o.etiket })));
    const metin = SDS.el("tr", {}, SDS.el("th", { metin: "Duyulan (karar anı)" }),
      ...ornekler.map((o) => SDS.el("td", { sinif: "kucuk", metin: o.pencereler[w].metin ? `“${o.pencereler[w].metin}”` : "–" })));
    const satirlar = veri.yontemler.map((m) => SDS.el("tr", {}, SDS.el("th", { metin: ADLAR[m] || m }),
      ...ornekler.map((o) => {
        const p = o.pencereler[w];
        const k = p.kararlar[m];
        if (!k) return SDS.el("td", { sinif: "soluk", metin: m === "Y4" ? "yalnızca 750 ms" : "–" });
        const dogru = DOGRU_KARAR[o.etiket] === k;
        const ol = p.olasilik[m];
        const td = SDS.el("td", { sinif: dogru ? "dogru" : "yanlis" },
          SDS.el("div", { metin: `${k === "INTERRUPT" ? "▼ KES" : "▷ DEVAM"} ${dogru ? "✓" : "✗"}` }));
        if (ol && ol.p != null) td.append(SDS.el("div", { sinif: "kucuk soluk", metin: `${ol.p.toFixed(2)} / ${ol.esik.toFixed(2)}` }));
        td.title = dogru ? "doğru karar" : "yanlış karar";
        return td;
      })));
    kararKutu.replaceChildren(uyari(),
      SDS.el("p", { sinif: "kucuk soluk", metin: "✓ doğru, ✗ yanlış karar. Söz kesmede doğru karar KES, geri bildirimde DEVAM. Y3/Y5 hücrelerinin altında: P(söz kesme) / eşik; P eşiğe ulaşırsa KES." }),
      SDS.el("div", { sinif: "tablo-kutu" }, SDS.el("table", { sinif: "karar-tablosu" },
        SDS.el("thead", {}, ust), SDS.el("tbody", {}, etiket, metin, ...satirlar))));
  }

  function olcumTablosu(w) {
    const satirlar = veri.olcumler.filter((r) => r.pencere === w);
    const tablo = SDS.el("table", {},
      SDS.el("thead", {}, SDS.el("tr", {}, ...["Yöntem", "Yanlış susma (geri bildirimde KES)", "Söz kesme yakalama", "Soru bağlamında yanlış susma", "ROC-AUC", "Gecikme (medyan)"].map((b) => SDS.el("th", { metin: b })))),
      SDS.el("tbody", {}, ...satirlar.map((r) => SDS.el("tr", {},
        SDS.el("th", { metin: (ADLAR[r.yontem] || r.yontem) + (r.esik_y2 ? `, eşik ${r.esik_y2} ms` : "") }),
        oranHucre(r.false_stop), oranHucre(r.catch), oranHucre(r.q_false_stop),
        SDS.el("td", { metin: r.auc != null ? r.auc.toFixed(2) : "–" }),
        SDS.el("td", { metin: SDS.ms(r.gecikme_medyan) })))));
    olcumKutu.replaceChildren(uyari(),
      SDS.el("p", { sinif: "kucuk soluk", metin: `Pencere ${w} ms. x/n (oran); altında %95 Wilson güven aralığı (GA). Yanlış susma düşük, yakalama yüksek olmalı. Gecikme ses akışındaki kesim anından, canlı ölçüm değil.` }),
      SDS.el("div", { sinif: "tablo-kutu" }, tablo));
  }

  function degerlendirme(d) {
    if (!d.satirlar.length) { degerKutu.replaceChildren(SDS.el("p", { sinif: "soluk", metin: "results/eval/evaluation.csv yok (python tools/evaluate.py)." })); return; }
    const satirlar = d.satirlar.filter((r) => r.alt_kume === "all");
    const tablo = SDS.el("table", {},
      SDS.el("thead", {}, SDS.el("tr", {}, ...["Yöntem", "Pencere", "Örnek", "Yanlış susma", "Söz kesme yakalama", "Gecikme (medyan)"].map((b) => SDS.el("th", { metin: b })))),
      SDS.el("tbody", {}, ...satirlar.map((r) => SDS.el("tr", {},
        SDS.el("th", { metin: STRATEJI[r.strateji] || r.strateji }), SDS.el("td", { metin: `${r.pencere} ms` }),
        SDS.el("td", { metin: `${r.n}${r.kesilmis ? ` (${r.kesilmis} kesilmiş)` : ""}` }),
        oranHucre(r.false_stop), oranHucre(r.catch),
        SDS.el("td", { metin: SDS.ms(r.gecikme_medyan) })))));
    degerKutu.replaceChildren(SDS.mesaj("uyari", "Veri uyarısı.", d.uyari),
      SDS.el("p", { sinif: "kucuk soluk", metin: "Kayıtlı oturumların gerçek VAD ile tekrar oynatılması (tools/replay_session.py + tools/evaluate.py); Y2 eşiği 600 ms." }),
      SDS.el("div", { sinif: "tablo-kutu" }, tablo));
  }

  SDS.ekranlar.karsilastirma = {
    kur,
    goster() { if (!yuklendi) { yuklendi = true; listele(); } },
  };
})();
