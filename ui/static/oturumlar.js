/* Oturumlar (tasarım örneğinin "Oturumlar" ekranı): tarihe göre liste, seçilen
   oturumun tamamının dalgası (WAV'ın iki kanalı), sesle eşzamanlı oynatma,
   bir ana tıklayıp dinleme, karar tablosu. Canlıyla aynı olay modeli. */
"use strict";

(() => {
  let $, dalga, ses, model = null, seviye = null, secili = null, sesVar = false;

  function kur() {
    $ = (id) => document.getElementById(id);
    dalga = new SDS.Dalga($("c2"), false);
    ses = $("ses2");
    $("oynat2").addEventListener("click", () => (ses.paused ? cal() : ses.pause()));
    for (const ad of ["play", "pause", "ended"]) ses.addEventListener(ad, dugmeYaz);
    $("c2").addEventListener("click", (e) => dinle(dalga.zaman(e.offsetX)));
    $("c2").addEventListener("keydown", (e) => {  // klavye: ok tuşları 5 sn, boşluk oynat/duraklat
      if (!model || !sesVar) return;
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        dinle(Math.max(0, Math.min(model.son, zaman() + (e.key === "ArrowRight" ? 5 : -5))), !ses.paused);
      } else if (e.key === " " || e.key === "Enter") { e.preventDefault(); $("oynat2").click(); }
    });
    requestAnimationFrame(kare);
  }

  /* Canlı oturum açıkken kayıt çalınmaz: iki ses karışır, mikrofona da girebilir. */
  function cal() {
    if (SDS.ekranlar.canli.canliSuruyor) {
      SDS.uyariKoy("cal", { tur: "uyari", oncelik: 25, ne: "Canlı oturum sürüyor.", yap: "Kaydı dinlemek için önce yukarıdan bitirin.", ayrinti: "" });
      return;
    }
    SDS.uyariKoy("cal", null);
    ses.play().catch(() => {});
  }

  function dugmeYaz() { $("oynat2").textContent = ses.paused ? "Oynat" : "Duraklat"; }

  async function listele() {
    const liste = $("liste");
    let veri;
    try { veri = await SDS.api("/api/oturumlar"); } catch (h) {
      liste.replaceChildren(SDS.el("p", { sinif: "bosluk", metin: "Liste alınamadı." }));
      SDS.uyariKoy("liste", { tur: "hata", oncelik: 30, ne: "Oturum listesi alınamadı.", yap: "Sayfayı yenileyin.", ayrinti: h.message });
      return [];
    }
    SDS.uyariKoy("liste", null);
    if (!veri.oturumlar.length) {
      liste.replaceChildren(SDS.el("p", { sinif: "bosluk", metin: "Kayıtlı oturum yok. Canlı ekranda bir oturum başlatın." }));
      return [];
    }
    const parcalar = [];
    let gun = null;
    for (const o of veri.oturumlar) {
      const t = SDS.oturumTarihi(o.id);
      if (t.gun !== gun) { gun = t.gun; parcalar.push(SDS.el("h2", { metin: gun })); }
      parcalar.push(SDS.el("button", { "data-id": o.id, "aria-current": o.id === secili ? "true" : "false", onclick: () => { location.hash = `oturumlar/${o.id}`; } },
        SDS.el("b", { metin: t.saat }),
        SDS.el("span", { metin: t.kod ? `${t.kod} ${SDS.ASAMALAR[t.asama] || t.asama} · ${SDS.yontem(o.yontem).kod}${o.deney && !o.deney.bitti ? " · eksik" : ""}` : SDS.yontemAdi(o.yontem) }),
        SDS.el("small", { metin: o.ses ? SDS.sa(o.sure_s) : "ses yok" })));
    }
    liste.replaceChildren(...parcalar);
    return veri.oturumlar;
  }

  function zaman() {  // çalan sesin oturum saati
    return ses.currentTime + (model && model.meta ? model.meta.wav_epoch_offset_s || 0 : 0);
  }

  async function sec(id) {
    secili = id;
    for (const b of $("liste").querySelectorAll("button[data-id]")) b.setAttribute("aria-current", b.dataset.id === id ? "true" : "false");
    const t = SDS.oturumTarihi(id);
    $("otb").textContent = `${t.gun} ${t.saat}`;
    $("otp").textContent = "Yükleniyor…";
    $("oynat2").disabled = true;
    ses.pause();
    let veri;
    try { veri = await SDS.api(`/api/oturum?id=${encodeURIComponent(id)}`); } catch (h) {
      $("otp").textContent = "Oturum açılamadı.";
      SDS.uyariKoy("oturum", { tur: "hata", oncelik: 30, ne: "Oturum açılamadı.", yap: "Listeden başka bir oturum seçin.", ayrinti: h.message });
      return;
    }
    SDS.uyariKoy("oturum", null);
    if (secili !== id) return;  // bu arada başka oturum seçildi
    const m = new SDS.OturumModeli();
    for (const e of veri.olaylar) m.uygula(e);
    model = m;
    seviye = null;
    sesVar = veri.ses;
    if (veri.ses) {
      try {
        const v = await SDS.api(`/api/seviye?oturum=${encodeURIComponent(id)}`);
        seviye = new SDS.Seviye();
        seviye.doldur(m.meta ? m.meta.wav_epoch_offset_s || 0 : 0, v);
        SDS.uyariKoy("seviye", null);
      } catch (h) {  // gizlenmez: ses varken "ses yok" çizilmesin
        seviye = null;
        SDS.uyariKoy("seviye", { tur: "hata", oncelik: 30, ne: "Ses seviyesi okunamadı.", yap: "Ses yine dinlenebilir; dalga gösterilemiyor.", ayrinti: h && h.message ? h.message : String(h) });
      }
      ses.src = SDS.sesAdresi(id);
    } else ses.removeAttribute("src");
    $("oynat2").disabled = !veri.ses;
    dugmeYaz();
    $("otp").textContent = veri.ses ? "Dinlemek istediğiniz ana tıklayın" : "Bu oturumun ses kaydı yok";
    if (veri.bozuk_satir) $("otp").textContent += ` · logda ${veri.bozuk_satir} okunamayan satır atlandı`;
    $("c2").setAttribute("aria-label", `${t.gun} ${t.saat} oturumu, ${SDS.sa(m.son)} dakika. ` +
      (veri.ses ? "Bir ana tıklayın ya da ok tuşlarıyla 5 saniye ileri geri gidin." : "Ses kaydı yok."));
    kararlar();
  }

  function dinle(t, oynat = true) {
    if (!model || !sesVar || t == null) return;
    ses.currentTime = Math.max(0, t - (model.meta ? model.meta.wav_epoch_offset_s || 0 : 0));
    if (oynat) cal();
  }

  function kararlar() {
    const kutu = $("kararlar");
    if (!model.kararlar.length) {
      kutu.replaceChildren(SDS.el("p", { sinif: "bosluk", metin: model.isaretler.length
        ? "Bu eski logda karar ayrıntısı yok; yalnızca kesinti anları çizelgede." : "Bu oturumda karar yok: asistan konuşurken araya girilmemiş." }));
      return;
    }
    const yontem = model.meta ? model.meta.strategy : null;
    const olasilikli = SDS.yontem(yontem).olasilik;
    const tablo = SDS.el("table", {},
      SDS.el("thead", {}, SDS.el("tr", {}, ...["Zaman", "Karar", "Duyulan", olasilikli ? "Söz kesme olasılığı" : "Neden", "Süre"].map((b) => SDS.el("th", { scope: "col", metin: b })))),
      SDS.el("tbody", {}, ...model.kararlar.map((k) => {
        const a = SDS.kararAciklama(k, model.meta);
        const neden = a.olasilik ? `${SDS.tr(a.olasilik.p)} (eşik ${SDS.tr(a.olasilik.esik)})`
          : a.kural && a.kural.deger != null ? `ses ${Math.round(a.kural.deger)} ms, eşik ${a.kural.esik} ms`
          : a.tur === "iptal" ? "hesaplanmadı" : yontem === "vad_only" ? "her ses söz kesme" : "–";
        return SDS.el("tr", { tabindex: "0", sinif: a.tur === "iptal" ? "iptal" : "", title: "Bu andan dinle", onclick: () => dinle(k.elapsed_s - 1.5),
          onkeydown: (e) => { if (e.key === "Enter") dinle(k.elapsed_s - 1.5); } },
          SDS.el("td", { metin: SDS.sa(k.elapsed_s) }), SDS.el("td", { metin: a.baslik }),
          SDS.el("td", { metin: a.metin ? `“${a.metin}”` : "metin yok" }), SDS.el("td", { metin: neden }),
          SDS.el("td", { metin: SDS.ms(a.sure) }));
      })));
    kutu.replaceChildren(tablo);
  }

  function kare() {
    if (model && !$("ekran-oturumlar").hidden) {
      dalga.ciz({ t0: 0, t1: Math.max(model.son, 1), simdi: sesVar ? zaman() : null, model, seviye, sesYok: !sesVar, son: model.son });
    }
    requestAnimationFrame(kare);
  }

  SDS.ekranlar.oturumlar = {
    kur,
    async goster() {
      const liste = await listele();  // her açılışta: yeni biten oturum da görünsün
      const hedef = decodeURIComponent(location.hash.split("/")[1] || "");  // #oturumlar/<oturum>
      if (hedef && hedef !== secili) sec(hedef);
      else if (!hedef && !secili && liste && liste.length) sec(liste[0].id);  // en yenisi
    },
    gizle() { if (ses) ses.pause(); SDS.uyariKoy("cal", null); SDS.uyariKoy("seviye", null); },
  };
})();
