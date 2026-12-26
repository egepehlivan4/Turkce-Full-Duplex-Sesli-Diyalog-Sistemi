// Headless Chrome (CDP): deney ekranında GERÇEK fare/klavye olaylarıyla tıklama denemesi.
// Sunucu: cd tests/unit && python deney_sahte_sunucu.py <port> <klasör> <sn>  (sahte donanım, YAPAY veri)
// node tests/browser/deney_tikla.js <port> <görüntü_klasörü> <genişlik> <yükseklik> [tam|kur KOD|devam KOD yeniden|atla]
const [port, out, W, H] = [process.argv[2], process.argv[3], +process.argv[4], +process.argv[5]];
const { spawn } = require("child_process");
const fs = require("fs");
const CHROME = process.env.CHROME || (process.platform === "win32" ? "C:/Program Files/Google/Chrome/Application/chrome.exe" : process.platform === "darwin" ? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" : "google-chrome");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
(async () => {
  const dir = fs.mkdtempSync(require("path").join(require("os").tmpdir(), "cdpd-"));
  const ch = spawn(CHROME, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${dir}`, `--window-size=${W},${H}`, "--autoplay-policy=no-user-gesture-required", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
  const wsUrl = await new Promise((res) => ch.stderr.on("data", (d) => { const m = String(d).match(/ws:\/\/[^\s]+/); if (m) res(m[0]); }));
  const ws = new WebSocket(wsUrl);
  await new Promise((r) => ws.addEventListener("open", r));
  let id = 0; const bekleyen = {}; const loglar = [];
  ws.addEventListener("message", (m) => { const d = JSON.parse(m.data); if (d.id && bekleyen[d.id]) { bekleyen[d.id](d); delete bekleyen[d.id]; } if (d.method === "Runtime.consoleAPICalled" || d.method === "Runtime.exceptionThrown") loglar.push(JSON.stringify(d.params).slice(0, 300)); });
  const cmd = (method, params = {}, sessionId) => new Promise((r) => { const i = ++id; bekleyen[i] = r; ws.send(JSON.stringify({ id: i, method, params, sessionId })); });
  const { result: { targetId } } = await cmd("Target.createTarget", { url: "about:blank" });
  const { result: { sessionId: s } } = await cmd("Target.attachToTarget", { targetId, flatten: true });
  const c = (m, p) => cmd(m, p, s);
  await c("Runtime.enable"); await c("Page.enable");
  await c("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: 1, mobile: false });
  const ev = async (expr) => { const r = await c("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true }); return r.result.result ? r.result.result.value : r.result; };
  const go = async (url) => { await c("Page.navigate", { url }); await sleep(1500); };
  const shot = async (ad) => { const r = await c("Page.captureScreenshot", { format: "png" }); fs.writeFileSync(`${out}/${ad}_${W}x${H}.png`, Buffer.from(r.result.data, "base64")); console.log("görüntü", ad); };
  // gerçek fare tıklaması: öğenin ortasına mousePressed/Released
  const tikla = async (secici, metin) => {
    const r = await ev(`(() => { const els = [...document.querySelectorAll(${JSON.stringify(secici)})].filter(e => e.offsetParent && (!${JSON.stringify(metin || "")} || e.textContent.trim().startsWith(${JSON.stringify(metin || "")}))); const e = els[0]; if (!e) return null; e.scrollIntoView({block:"center"}); const b = e.getBoundingClientRect(); return {x: b.x + b.width/2, y: b.y + b.height/2, dis: e.disabled}; })()`);
    if (!r) throw new Error(`bulunamadı: ${secici} ${metin || ""}`);
    if (r.dis) throw new Error(`kapalı düğme: ${secici} ${metin || ""}`);
    for (const type of ["mousePressed", "mouseReleased"]) await c("Input.dispatchMouseEvent", { type, x: r.x, y: r.y, button: "left", clickCount: 1 });
    console.log("tıklandı", secici, metin || ""); await sleep(600);
  };
  const arastirmaci = async () => { if (!(await ev("document.getElementById(\"dArastirmaci\").open"))) await tikla("#dArastirmaci summary"); };
  const yaz = async (metin) => { for (const ch2 of metin) await c("Input.dispatchKeyEvent", { type: "char", text: ch2 }); };
  const durum = () => ev(`fetch("/api/deney",{headers:{"X-Anahtar":document.querySelector("meta[name=anahtar]").content}}).then(r=>r.json())`);
  const kontrol = (kosul, mesaj) => { console.log(kosul ? "GEÇTİ" : "KALDI", mesaj); if (!kosul) process.exitCode = 1; };
  const bekle = async (kosul, ms) => { const son = Date.now() + ms; while (Date.now() < son) { if (await kosul()) return true; await sleep(300); } return false; };
  const sekmeler = () => ev(`[...document.querySelectorAll("[data-sekme]")].filter(b=>!b.hidden).map(b=>b.dataset.sekme).join(",")`);
  const url = `http://127.0.0.1:${port}/`;
  const MOD = process.argv[6] || "tam", KOD = process.argv[7] || "K01";
  try {
    if (MOD === "kur") {  // KOD'u aç, alıştırmayı başlat ve bırak (sonra sunucu kesilecek)
      await go(url + "#deney");
      await tikla("#dKod"); await yaz(KOD); await tikla("#dKumanda button", "Aç");
      await tikla("#dOnam"); await tikla("#dKumanda button", "Devam");
      await arastirmaci(); await tikla("#dArac button", "Mikrofon denemesini atla");
      await tikla("#dKumanda button", "Başla"); await sleep(2500);
      const x = await durum(); kontrol(x.oturum && x.oturum.calisiyor && x.adim === "alistirma", `${KOD} alıştırma sürüyor`);
      throw new Error("__son");
    }
    if (MOD === "devam") {  // sunucu yeniden başladıktan sonra: kaldığı yerden
      await go(url + "#deney");
      await tikla("#dKod"); await yaz(KOD); await tikla("#dKumanda button", "Aç");
      let x = await durum();
      const kalan = x.adim, SIRA = ["onam", "ses_kontrolu", "alistirma", "A", "mola", "B", "bitis"];
      const a = x.adimlar.find((s2) => s2.ad === kalan);
      kontrol(a && a.durum === "yarim", `${KOD} kaldığı adımda açıldı, adım 'yarım' (${kalan}/${a && a.durum})`);
      kontrol(x.son_deneme && x.son_deneme.durum === "eksik", `yarıda kalan deneme 'eksik' (sebep: ${x.son_deneme && x.son_deneme.sebep})`);
      await shot(`d8-devam-${KOD}`);
      if (process.argv[8] === "atla") {
        await tikla("#dKumanda button", "Eksik bırak");
        x = await durum(); kontrol(SIRA.indexOf(x.adim) > SIRA.indexOf(kalan) && x.adimlar.find((s2) => s2.ad === kalan).durum === "atlandi", `eksik bırakıldı, sonraki adım ${x.adim}`);
      } else {
        await tikla("#dKumanda button", "Yeniden yap"); await tikla("#dKumanda button", "Başla"); await sleep(1500);
        x = await durum(); kontrol(x.oturum.calisiyor, "yarım adım yeniden başladı");
        await arastirmaci(); await tikla("#dArac button", "Erken bitir");
        x = await durum(); kontrol(SIRA.indexOf(x.adim) > SIRA.indexOf(kalan), `yeniden yapılan adım bitti, sonraki adım ${x.adim}`);
      }
      await arastirmaci(); await tikla("#dArac button", "Deneyi kapat");
      x = await durum(); kontrol(x.acik, "parolasız kapatma reddedildi (katılımcı diğer ekranları açamaz)");
      await ev(`document.getElementById("dKapatParola").focus()`); await yaz(process.env.SDS_PAROLA || "yapay-deney-parolasi");
      await tikla("#dArac button", "Deneyi kapat");
      x = await durum(); kontrol(!x.acik && await sekmeler() === "canli,oturumlar,karsilastirma,deney", "deney kapatılınca sekmeler açıldı");
      await ev(`location.hash = "oturumlar"`); await sleep(2500);
      const liste = await ev(`[...document.querySelectorAll("#liste button[data-id]")].map(b=>b.dataset.id).filter(i=>i.startsWith(${JSON.stringify(KOD)})).length`);
      kontrol(liste > 0, `araştırmacı Oturumlar'da ${KOD} oturumlarını görüyor (${liste})`);
      await shot(`d9-oturumlar-${KOD}`);
      throw new Error("__son");
    }
    await go(url + "#deney");
    await shot("d1-giris");
    // kodu gerçek klavyeyle yaz, Aç'a bas
    await tikla("#dKod"); await yaz("K01");
    await tikla("#dKumanda button", "Aç");
    let d = await durum();
    kontrol(d.acik && d.adim === "onam", `açıldı, adım onam (adım=${d.adim})`);
    kontrol(await sekmeler() === "deney", `deney açıkken yalnızca Deney sekmesi (${await sekmeler()})`);
    const kilit = await ev(`fetch("/api/oturumlar",{headers:{"X-Anahtar":document.querySelector("meta[name=anahtar]").content}}).then(r=>r.status)`);
    kontrol(kilit === 423, `diğer ekranın API'si kapalı (${kilit})`);
    await shot("d2-onam");
    // sekme değiştirmeye çalış: hash ile Oturumlar -> Deney'de kalmalı
    await ev(`location.hash = "oturumlar"`); await sleep(800);
    kontrol(await ev(`!document.getElementById("ekran-deney").hidden && document.getElementById("ekran-oturumlar").hidden`), "sekme değiştirme denemesi: Deney ekranında kalındı");
    await tikla("#dOnam"); await tikla("#dKumanda button", "Devam");
    await tikla("#dKumanda button", "Sesi dinle");
    await tikla("#dKumanda button", "Mikrofonu dene"); await sleep(2500);
    await shot("d3-ses");
    await tikla("#dKumanda button", "Devam");
    d = await durum(); kontrol(d.adim === "alistirma", `ses kontrolü bitti (adım=${d.adim})`);
    await tikla("#dKumanda button", "Başla");
    // kart çıkmasını bekle
    const kartCikti = await bekle(async () => ev(`!document.getElementById("dKart").hidden`), 12000);
    kontrol(kartCikti, "alıştırmada kart çıktı");
    await shot("d4-kart");
    const gizli = await ev(`(() => { const t = document.getElementById("ekran-deney").innerText; return !/Y1|Y5|vad_only|context|Yalnızca VAD|Bağlam/.test(t) && !document.querySelector("#ekran-deney canvas"); })()`);
    kontrol(gizli, "katılımcı ekranında yöntem adı ve dalga yok");
    kontrol(await ev(`document.getElementById("suren").hidden`), "üst satırda Canlı'nın 'oturum sürüyor / Bitir' düğmesi yok");
    // sayfayı yenile: oturum sürerken
    await go(url);
    d = await durum();
    kontrol(d.oturum && d.oturum.calisiyor && await ev(`!document.getElementById("ekran-deney").hidden`), "yenileme sonrası Deney ekranı ve süren oturum geri geldi");
    await shot("d5-yenileme");
    const bitti = await bekle(async () => { const x = await durum(); return x.adim === "A"; }, 30000);
    kontrol(bitti, "alıştırma süre dolunca bitti, adım A");
    // A: başlat, sonra araştırmacı yarıda keser
    await tikla("#dKumanda button", "Başla"); await sleep(2500);
    await arastirmaci(); await tikla("#dArac button", "Yarıda kes");
    d = await durum();
    kontrol(d.adim === "A" && d.adimlar.find((a) => a.ad === "A").durum === "yarim", "yarıda kesilen A 'yarım'");
    await shot("d6-yarim");
    await tikla("#dKumanda button", "Yeniden yap");
    await tikla("#dKumanda button", "Başla"); await sleep(2000);
    // tarayıcı sekmesini kapatıp yeniden aç (oturum sunucuda sürer)
    await c("Page.navigate", { url: "about:blank" }); await sleep(1500);
    await go(url);
    d = await durum();
    kontrol(d.oturum && d.oturum.calisiyor, "tarayıcı kapanıp açılınca oturum sürüyordu");
    await arastirmaci(); await tikla("#dArac button", "Erken bitir");
    d = await durum(); kontrol(d.adim === "mola", `A erken bitirildi (tamam), adım mola (${d.adim})`);
    await shot("d7-mola");
    await tikla("#dKumanda button", "Devam");
    await tikla("#dKumanda button", "Başla"); await sleep(2000);
    d = await durum(); kontrol(d.oturum.calisiyor && d.adim === "B", "B başladı");
    console.log("B sürerken bırakıldı (sunucu Ctrl+C ile kapatılacak)");
  } catch (e) { if (e.message !== "__son") { console.log("HATA", e.message); process.exitCode = 1; } }
  console.log("konsol:", loglar.filter((l) => /error|exception/i.test(l)).slice(0, 5));
  ws.close(); ch.kill(); setTimeout(() => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch (_) {} }, 1500);
})();
