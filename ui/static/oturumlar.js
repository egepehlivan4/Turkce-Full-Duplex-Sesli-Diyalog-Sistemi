/* Oturumlar: kayıtlı oturumun çizelgesi, sesle eşzamanlı oynatma, bir ana
   tıklayıp dinleme. Canlıyla aynı olay modeli (OturumModeli). */
"use strict";

(() => {
  const SN_PIKSEL = 18;  // en az; ~45 sn'ye kadar oturum ekrana sığar, uzunlar kayar
  let liste, baslik, ses, sesNot, kaydir, cizelgeKap, cizelge, anlik, kararTablo;
  let model = null, secili = null, yuklendi = false, sonCizim = -1;

  function kur(el) {
    liste = SDS.el("div", { sinif: "liste" });
    baslik = SDS.el("h2", { metin: "Bir oturum seçin" });
    ses = SDS.el("audio", { controls: true, preload: "auto" });
    ses.hidden = true;
    sesNot = SDS.el("div");
    cizelgeKap = SDS.el("div");
    kaydir = SDS.el("div", { sinif: "cizelge-kaydir" }, cizelgeKap);
    cizelge = new SDS.Cizelge(cizelgeKap, [{ id: "kullanici", ad: "Kullanıcı" }, { id: "asistan", ad: "Asistan" }],
      { tikla: dinle });
    anlik = SDS.el("div", { sinif: "altyazi" });
    kararTablo = SDS.el("div", { sinif: "tablo-kutu" });
    const sol = SDS.el("div", { sinif: "panel" },
      SDS.el("div", { sinif: "satir" }, SDS.el("h2", { sinif: "yay", metin: "Kayıtlı oturumlar" }),
        SDS.el("button", { metin: "Yenile", onclick: listele })), liste);
    const sag = SDS.el("div", { sinif: "ekran" },
      SDS.el("div", { sinif: "panel" }, baslik, sesNot, ses),
      SDS.el("div", { sinif: "panel" },
        SDS.el("p", { sinif: "soluk kucuk", metin: "Çizelgede bir ana tıklayın: ses o andan çalar." }), kaydir),
      SDS.el("div", { sinif: "panel" }, SDS.el("h3", { metin: "Bu anda" }), anlik),
      SDS.el("div", { sinif: "panel" }, SDS.el("h3", { metin: "Kararlar" }), kararTablo));
    el.append(SDS.el("div", { sinif: "iki-sutun" }, sol, sag));
    ses.addEventListener("timeupdate", () => ciz(true));
    ses.addEventListener("seeked", () => ciz(true));
    window.addEventListener("resize", () => ciz(false));
  }

  async function listele() {
    let veri;
    try { veri = await SDS.api("/api/oturumlar"); } catch (h) { liste.replaceChildren(SDS.mesaj("hata", "Liste alınamadı.", h.message)); return; }
    if (!veri.oturumlar.length) { liste.replaceChildren(SDS.el("p", { sinif: "soluk", metin: "Kayıtlı oturum yok." })); return; }
    liste.replaceChildren(...veri.oturumlar.map((o) => {
      const y = o.yontem === "never" ? "yönergeli kayıt" : `${SDS.yontem(o.yontem).kod} · ${SDS.yontem(o.yontem).ad}`;
      const tarih = o.id.replace(/^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})$/, "$3.$2.$1 $4:$5");
      return SDS.el("button", { "aria-pressed": o.id === secili ? "true" : "false", onclick: () => sec(o.id), "data-id": o.id },
        SDS.el("div", { metin: tarih }),
        SDS.el("div", { sinif: "soluk kucuk", metin: `${y} · ${SDS.sure(o.sure_s)} · ${o.ses ? "ses var" : "ses yok"}` }));
    }));
  }

  function zaman() {  // çalan sesin oturum saati
    const ofset = model && model.meta ? (model.meta.wav_epoch_offset_s || 0) : 0;
    return ses.currentTime + ofset;
  }

  async function sec(id) {
    secili = id;
    for (const b of liste.querySelectorAll("button[data-id]")) b.setAttribute("aria-pressed", b.dataset.id === id ? "true" : "false");
    let veri;
    try { veri = await SDS.api(`/api/oturum?id=${encodeURIComponent(id)}`); } catch (h) { sesNot.replaceChildren(SDS.mesaj("hata", "Oturum açılamadı.", h.message)); return; }
    model = new SDS.OturumModeli();
    for (const e of veri.olaylar) model.uygula(e);
    const yontem = model.meta ? model.meta.strategy : null;
    baslik.textContent = `${id} · ${yontem === "never" ? "yönergeli kayıt" : SDS.yontem(yontem).kod + " · " + SDS.yontem(yontem).ad} · ${SDS.sure(model.son)}`;
    sesNot.replaceChildren();
    if (veri.ses) {
      ses.hidden = false;
      ses.src = SDS.sesAdresi(id);
    } else {
      ses.hidden = true;
      ses.removeAttribute("src");
      sesNot.append(SDS.mesaj("uyari", "Ses kaydı yok.", "Bu oturumun WAV dosyası bu bilgisayarda değil (WAV'lar git'e girmez). Çizelge yine gösterilir."));
    }
    if (veri.bozuk_satir) sesNot.append(SDS.mesaj("uyari", "Logda okunamayan satır var.", `${veri.bozuk_satir} satır atlandı.`));
    kararlar();
    ciz(false);
  }

  function dinle(t) {
    if (!model || ses.hidden) return;
    const ofset = model.meta ? (model.meta.wav_epoch_offset_s || 0) : 0;
    ses.currentTime = Math.max(0, t - ofset);
    ses.play().catch(() => {});
  }

  function ciz(sesten) {
    if (!model) return;
    const sure = Math.max(model.son, 1);
    const genislik = Math.max(kaydir.clientWidth, sure * SN_PIKSEL);
    cizelgeKap.style.width = `${genislik}px`;
    const t = ses.hidden ? null : zaman();
    if (sesten && t != null && Math.abs(t - sonCizim) < 0.05) return;
    sonCizim = t;
    cizelge.ciz(model.ogeler(sure), model.isaretler, 0, sure, t);
    if (sesten && t != null && !ses.paused) {  // oynatma çizgisi görünür kalsın
      const x = (t / sure) * genislik;
      if (x < kaydir.scrollLeft + 100 || x > kaydir.scrollLeft + kaydir.clientWidth - 100) kaydir.scrollLeft = x - kaydir.clientWidth / 3;
    }
    const an = t != null ? t : null;
    const kul = an != null ? model.kullanici.find((u) => u.bas <= an && an <= (u.son ?? sure)) : null;
    const asi = an != null ? model.asistan.find((a) => a.bas <= an && an <= a.son) : null;
    anlik.replaceChildren(
      SDS.el("div", { sinif: "konusan", metin: `Kullanıcı · ${an != null ? SDS.sure(an) : "–"}` }),
      SDS.el("div", { sinif: "metin", metin: kul ? (kul.metin || "(konuşuyor)") : "…" }),
      SDS.el("div", { sinif: "konusan", metin: "Asistan" }),
      SDS.el("div", { sinif: "metin asistan", metin: asi ? asi.metin : "…" }));
  }

  function kararlar() {
    if (!model.kararlar.length) { kararTablo.replaceChildren(SDS.el("p", { sinif: "soluk", metin: "Bu oturumda barge-in kararı yok." })); return; }
    const tablo = SDS.el("table", {},
      SDS.el("thead", {}, SDS.el("tr", {}, ...["Zaman", "Karar", "Duyulan", "P(söz kesme) / eşik", "Gecikme"].map((b) => SDS.el("th", { metin: b })))),
      SDS.el("tbody", {}, ...model.kararlar.map((k) => {
        const d = k.strategy_details;
        const p = d ? `${d.p_interruption.toFixed(2)} / ${d.threshold.toFixed(2)}` : "olasılık yok";
        return SDS.el("tr", { onclick: () => dinle(k.elapsed_s - 1.5) },
          SDS.el("td", { metin: SDS.sure(k.elapsed_s) }),
          SDS.el("td", { metin: (SDS.KARARLAR[k.decision] || k.decision) + (k.source === "pre_audio" ? " (ses başlamadan)" : "") }),
          SDS.el("td", { metin: k.pencere && k.pencere.asr_text ? `“${k.pencere.asr_text}”` : "–" }),
          SDS.el("td", { metin: p }),
          SDS.el("td", { metin: SDS.ms(k.decision_latency_ms) }));
      })));
    kararTablo.replaceChildren(tablo);
  }

  SDS.ekranlar.oturumlar = {
    kur,
    async goster() {
      if (!yuklendi) { yuklendi = true; await listele(); }
      const hedef = decodeURIComponent((location.hash.split("/")[1] || ""));  // #oturumlar/<oturum>
      if (hedef && hedef !== secili) sec(hedef);
      else ciz(false);
    },
  };
})();
