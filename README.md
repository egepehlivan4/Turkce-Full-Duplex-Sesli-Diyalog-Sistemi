# Türkçe Full-Duplex Sesli Diyalog Sistemi

TÜBİTAK 2209-A başvurusu için fizibilite çalışması. Amaç satışa hazır bir
ürün değil, **ölçülebilir bir deney**: tamamen yerel (Ollama + faster-whisper + piper-tts) bir Türkçe sesli diyalog hattı kurup, kullanıcı asistanın
sözünü kestiğinde (barge-in) farklı kesinti stratejilerinin davranışını
ve gecikmesini ölçmek. Sistem; mikrofon → VAD → iki kademeli ASR →
LLM → TTS → hoparlör hattını tek bir durum makinesiyle (`Controller`)
birleştirir ve her oturumu (ses kaydı + olay günlüğü) analiz edilebilir
şekilde diske yazar. Uygulanan stratejiler: `vad_only` (Y1) ve
`duration` (Y2, süre eşiği); karar altyapısı (`modules/decision.py`,
`modules/context.py`) ileride sınıflandırıcı/LLM hakemi yöntemlerini
aynı pencerelerde karşılaştırmaya göre tasarlandı.

## 1. Mimari

```
mikrofon ──▶ VAD ──▶ StreamingASR ──▶ Controller ──▶ LLM ──▶ TTS ──▶ hoparlör
(MicStream)         (partial: tiny      (LISTEN /                  (SpeakerOut)
                      final: small)      THINKING /
                                         SPEAK)
                           ▲                 │
                           └── barge-in (kesinti kararı) ──┘
```

| Modül | Dosya | Tek cümlelik görevi |
|---|---|---|
| Ses I/O | `modules/audio_io.py` | `MicStream` sürekli mikrofon okur, `SpeakerOut` anında kesilebilir şekilde hoparlöre çalar (stream program boyunca açık kalır). |
| VAD | `modules/vad.py` | silero-vad ile ses chunk'larını işleyip `SPEECH_START` / `SPEECH_END` olayları üretir. |
| ASR | `modules/asr.py` | `ASR` faster-whisper ile tek seferlik transcribe yapar; `StreamingASR` konuşma sürerken hızlı bir modelle (partial) ara metin, konuşma bitince (`close_utterance()` + worker'da `transcribe_final()`) daha kaliteli bir modelle (final) kesin metin üretir; `discard()` konuşmayı transcribe etmeden kapatır; `transcribe_decision()` karar için tiny'yi bloklamadan dener (meşgulse çalışmaz); aynı anda tek transcribe çalışır; pre-roll tamponu ve teşhis için `results/debug/utt_<n>.wav` kaydı içerir. |
| LLM | `modules/llm.py` | Ollama `/api/chat` ile streaming sohbet; sistem promptunu `prompts/system_tr.txt`'ten okur, cümle cümle (`stream_sentences`) üretir, `cancel()` ile anında durdurulabilir. |
| TTS | `modules/tts.py` | piper-tts ile Türkçe metni sese çevirir. |
| Strateji | `modules/strategies.py` | Barge-in kararını verir (`INTERRUPT`/`WAIT`/`IGNORE`): `VadOnlyStrategy` (Y1, `vad_only`; SPEAK'te konuşma başlar başlamaz keser) ve `DurationStrategy` (Y2, `duration`; karar penceresinde `voiced_ms >= BARGE_IN_MIN_DURATION_MS` ise keser, değilse yok sayar), `AcousticStrategy` (Y3, `acoustic`) ve `ContextStrategy` (Y5, `context`): `BARGE_IN_MODEL_DIR`'deki ağaç modeli (`tree_model` + `features`), P(interruption) modelin eşiğine ulaşınca keser. |
| Karar motoru | `modules/decision.py` | `DecisionEngine`: donanımsız, ses-akışı zamanlı; onset'ten 300/500/750 ms pencereleri için yalnızca o ana kadarki bilgiyi taşıyan `DecisionSnapshot` (ses, VAD olasılıkları, `voiced_ms`, pencere anında hazır ASR, asistan bağlamı) üretir. |
| Asistan bağlamı | `modules/context.py` | Saf fonksiyonlar: asistanın AYNI turunda tamamlanan önceki cümle (turun ilk cümlesinde yok), o ana kadar söylenen kısım, kelime sayısı, cümle başından beri geçen süre, `is_question` (Türkçe I/İ doğru küçültülür). |
| Controller | `modules/controller.py` | `LISTEN`/`THINKING`/`SPEAK` durum makinesi, konuşma geçmişi, `SessionLogger` (olay günlüğü) ve `SessionRecorder` (iki kanallı ses kaydı). |

Ana döngü (mikrofon → VAD → ASR → durum kararları) tek bir thread'de
çalışır ve hiç bloklanmaz; konuşma bitince durum hemen `THINKING` olur,
final ASR → LLM → TTS → hoparlör ayrı bir worker thread'de yapılır
(asyncio yok, thread tabanlı). Worker'lar sıraya girer: yeni worker
öncekini bekler, böylece aynı anda tek worker LLM/TTS/hoparlörü
kullanır ve konuşma geçmişi sırası korunur. Barge-in olduğunda worker
beklenmeden hoparlör susturulur, LLM isteği iptal edilir ve kullanıcının
yeni konuşması (pre-roll dahil) kaybolmadan ASR'a akmaya devam eder.
Strateji `IGNORE` derse o konuşma bitene kadar tekrar sorulmaz ve
konuşma atılır; `WAIT`'te kalırken asistan susarsa konuşma normal
kullanıcı turu olur.

## 2. Gereksinimler

- **Python 3.10+** (geliştirme ve testler Python 3.13 ile yapıldı).
- **[Ollama](https://ollama.com)** yerel olarak çalışıyor olmalı
  (`http://localhost:11434`) ve `gemma3:4b` modeli kurulu olmalı
  (varsayılan `LLM_MODEL`).
- **Kulaklık zorunlu.** Sistemde yankı giderme (echo cancellation) yok;
  hoparlörden çıkan ses mikrofona karışırsa VAD bunu kullanıcı konuşması
  sanıp yanlışlıkla asistanın sözünü keser.
- Donanım: geliştirme ve ölçümler **macOS, Apple Silicon (M4), CPU**
  üzerinde yapıldı (`ASR_DEVICE=cpu`, `ASR_COMPUTE_TYPE=int8`).
  Windows'ta NVIDIA GPU varsa `.env`'de `ASR_DEVICE=cuda`,
  `ASR_COMPUTE_TYPE=float16` denenebilir (bkz. `.env.example`).

## 3. Kurulum

`models/` klasörü ve `.env` dosyası git'e dahil değildir (bkz.
`.gitignore`); kurulumdan sonra model indirme adımı herkes için gerekir.

### macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env            # gerekirse değerleri düzenleyin

python scripts/download_models.py   # piper TTS sesini models/ altına indirir

# Ollama (bir kere): brew install ollama  ya da https://ollama.com/download
ollama pull gemma3:4b
```

Mikrofon izni: **System Settings → Privacy & Security → Microphone**
bölümünden terminal/IDE uygulamasına izin verin (bkz. `tests/test_mic.py`).

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env

python scripts\download_models.py

# Ollama: https://ollama.com/download adresinden kurun
ollama pull gemma3:4b
```

Mikrofon izni: **Ayarlar → Gizlilik ve güvenlik → Mikrofon** bölümünden
uygulamanın mikrofona erişimine izin verin.

### Her iki platformda ortak notlar

- `requirements.txt` içinde `python-dotenv` **yoktur**; kuruluysa
  `config.py` `.env` dosyasını otomatik okur, kurulu değilse ortam
  değişkenlerini kendiniz export etmeniz gerekir (ya da
  `pip install python-dotenv`).
- `scripts/download_models.py` yalnızca **piper TTS sesini** indirir.
  faster-whisper modelleri (`tiny`, `small`) ilk kullanımda Hugging Face
  Hub'dan otomatik indirilip yerel önbelleğe kaydedilir; ilk
  `python main.py` çalıştırması bu yüzden internet ister ve biraz
  yavaş başlar.
- Kurulumu doğrulamak için: `python tests/test_mic.py` (mikrofon),
  `python modules/tts.py "Merhaba"` (piper sesi).

## 4. Çalıştırma

```bash
python main.py
```

Açılışta modeller yüklenir ve ısıtılır; ısınma süreleri ekrana yazılır
(`ASR ısınma (partial/tiny)`, `ASR ısınma (final/small)`, `LLM ısınma`).
Sonrasında canlı diyalog döngüsü başlar ve ekranda sade bir akış görünür:

- `[LISTEN]` / `[THINKING]` / `[SPEAK]` — durum değişimleri
- `Sen: ...` — ASR'ın ürettiği final metin
- `Asistan: ...` — gerçekten çalınan her cümle
- `⚡ KESİLDİ (xx ms)` — bir barge-in anında, hoparlörün susma gecikmesiyle

**Ctrl+C** ile çıkış temizdir: worker iptal edilir, ASR/hoparlör/mikrofon
kapatılır, oturum ses kaydı diske yazılır ve bir özet basılır (tur
sayısı, kesinti sayısı — SPEAK'teki gerçek barge-in ve THINKING'deki
kesintiler ayrı —, yanıt gecikmesi ve (yalnızca SPEAK) kesinti gecikmesi
listeleri, log/ses kaydı yolları).

`modules/controller.py` doğrudan da çalıştırılabilir (`python
modules/controller.py`) — `main.py` ile aynı işi yapar.

### Web arayüzü: `python app.py`

Sunum için yerel web arayüzü (Türkçe; görünüm `docs/tasarim/tasarim-ornegi.html`
örneğine göre: koyu sahne, büyük durum yazısı, iki şeritli dalga; 1280x720
ve 1920x1080'de taşma yok). Yeni bağımlılık yok: standart kütüphane HTTP
sunucusu + SSE, düz HTML/CSS/JS; CDN ve internet kullanılmaz. Yazı tipi
Archivo yerel: `ui/static/fonts/` (SIL Open Font License, `OFL.txt`).
`main.py` aynen çalışmaya devam eder.

```bash
python app.py                                  # canlı: modelleri yükler, tarayıcıyı açar (kulaklık takın)
python app.py --oynat 20261225_225220          # yedek sunum: kayıt canlıymış gibi akar
python app.py --oynat 20261225_225220 --hiz 2  # iki kat hızlı
python app.py --port 8800 --tarayici-acma      # başka port, tarayıcıyı kendin aç
```

Ekranlar:

- **Canlı.** Gösterilenler:
  - büyük durum yazısı (Dinliyor / Düşünüyor / Konuşuyor; asistan konuşurken kullanıcı da konuşuyorsa "ve aynı anda dinliyor")
  - akan dalga (son 13 sn): üstte kullanıcı (mikrofon), altta asistan (hoparlör). Seviyeler GERÇEK: 20 ms'lik RMS (dB). Ayrı bir arayüz thread'i (`ui/levels.py` `LiveLevels`) kayıtçının zaten tuttuğu ses parçalarını kilitsiz okur, 100 ms'de bir yayınlar; karar thread'i beklemez. Görsel ölçek: gürültü tabanı (+6 dB) sıfır, oturumun tepe seviyesi bir; sessizlik yalnızca ince taban çizgisi olarak görünür.
  - loglardan: konuşma sözleri, kullanıcı ve asistanın aynı anda konuştuğu anlar (çakışma bandı), "Sustu" (söz kesme), "Devam etti" (geri bildirim sayıldı) ve kısa gri çizgi (asistan sesi başlamadan iptal). Art arda gelen etiketler ayrı satıra iner, sığmayan yazısız kalır.
  - Başlat / Bitir ve yöntem seçimi (Y1, Y2, Y3, Y5). Modeller açılışta bir kez yüklenir. Oturum sürerken başka yönteme basılırsa oturum bitirilip yeni yöntemle hemen yeni oturum açılır ("Bekleyin" görünür). Modeli olmayan yöntem üstü çizili ve seçilemez.
  - "Bitir" kapanışı en çok 12 sn bekler (süren ASR/LLM isteği); bu sürede kapanmazsa sessizce başarı sayılmaz, hata yazar ve yeniden denenebilir. Başka sekmeye geçilince canlı oturum sürer; üst satırda "Canlı oturum sürüyor" ve "Bitir" düğmesi görünür. Canlı oturum açıkken Oturumlar'da kayıt çalınmaz (iki ses karışır, mikrofona girebilir).
  - konuşma metni ve son karar: Y3/Y5'te söz kesme olasılığı ve eşik; Y1/Y2'de olasılık yerine kuralın nedeni ("Ses 640 ms sürdü, eşik 600 ms"); karar süresi (hedef 750 ms). Kart asistan konuşurken verilen son kararı gösterir; asistan sesi başlamadan iptal edilen yanıt kartın yerini almaz, altında kısa bir not olarak yazar.

  Uyarılar (Ollama kapalı, mikrofon izni, model yok, kulaklık) sahnenin üstünde tek satırdır: ne oldu, ne yapmalı, varsa tek düğme ("Yeniden dene"); teknik ayrıntı "Ayrıntı"nın içinde. Birden fazlaysa en önemlisi görünür, diğerleri "N uyarı daha" ile açılır. Kırmızı yalnızca hata ve yanlış karar içindir.
- **Oturumlar.** Tarihe göre liste; seçilen oturumun tamamının dalgası (WAV'ın iki kanalından, `/api/seviye`). Ses dalgayla eşzamanlı oynar. Bir ana tıklanınca ya da dalga odaktayken ok tuşlarıyla (5 sn) o andan dinlenir; boşluk oynatır/duraklatır. Karar tablosu (satıra tıklayınca o andan dinlenir; iptaller soluk). Liste ekran her açıldığında yenilenir. Sekme değişince ses durur. WAV'ı olmayan eski oturumda düz bloklar ve "ses yok" çizilir. Doğrudan bağlantı: `#oturumlar/<oturum>`.
- **Karşılaştırma.** Kaynaklar `tools/compare_methods.py` çıktıları (`results/compare/<ad>_samples.csv`, `<ad>.csv`, `<ad>.md`) ve `tools/evaluate.py` çıktısı (`results/eval/evaluation.csv`). Gösterilenler:
  - her kayıt için matris: konuşmalar (geri bildirim / söz kesme), karar anında duyulan söz, her yöntemin kararı (Sustu / Devam; yanlışsa kırmızı) ve o kayıttaki x/n
  - tüm kayıtlar birlikte: x/n büyük, araçların yazdığı %95 Wilson güven aralığı altında küçük; çevrimdışı tekrar (Y1/Y2) tablosu
  - pencere (300/500/750 ms) ve model seçimi; canlıda seçili yöntemin satırı vurgulu

  Değerler araçların yazdığı gibidir, yeniden hesaplanmaz. Veri uyarısı bir kez, başlığın yanında yazar.

Deney (katılımcı) ekranı yoktur.

Yedek sunum modu (`--oynat`) mikrofon, hoparlör, Ollama, whisper, torch
ve sınıflandırıcı modelini yüklemez. Kaydın olayları özgün zamanlamasıyla
aynı ekrana akar ve üstte "Kayıttan oynatılıyor" yazar. Ses tarayıcıda
oturumun WAV'ından çalar, dalga WAV'ın iki kanalından çizilir; WAV yoksa
yalnızca bloklar ve metinler akar. "Duraklat" olayları ve saati durdurur,
"Oynat" kaldığı yerden sürdürür, "Başa dön" baştan başlatır; sekme değişince
oynatma duraklar. Bir yönteme basmak o yöntemle kaydedilmiş en yeni diyalog
oturumunu açar (önce sesi ve kararı olan; `/api/kayit-sec`). Kayıttaki
kararlar değişmez; başka yöntemin davranışı yalnızca kendi kaydında görülür.
O yöntemle kayıt yoksa düğme seçilemez.

Güvenlik ve eşzamanlılık:

- Sunucu yalnızca `127.0.0.1`'e bağlanır. `Host` başlığı denetlenir (DNS rebinding'e karşı).
- `/api/*` her açılışta üretilen rastgele bir oturum anahtarı ister. Anahtar sayfaya gömülür, sayfa onu `X-Anahtar` başlığıyla gönderir.
- Komut istekleri (POST) yalnızca bu sunucunun `Origin`'inden kabul edilir.
- Olaylar `SessionLogger` dinleyicisinden sınırlı bir kuyruğa (`ui/events.py`) `put_nowait` ile gider. Tarayıcı yavaşsa olay atılır ve sayfada "… olay gösterilmedi" yazar. Ses ve karar thread'leri asla beklemez.
- Karar mantığı kopyalanmaz: canlı ekran `Controller`'ın kendi log olaylarını gösterir.

Ölçülen (sahte donanım, gerçek zamanlı tempo, 10 tekrar, M4; arayüz açık
modlarda canlı seviye thread'i de çalışır; `cd tests/unit && python ui_latency_bench.py 10`):

| mod | gecikme medyan (ms) | gecikme en çok (ms) | kuyruk medyan (ms) | atılan olay |
|---|---|---|---|---|
| arayüz kapalı | 846,5 | 859,6 | 0,15 | 0 |
| arayüz açık, tarayıcı yok | 838,7 | 853,0 | 0,17 | 0 |
| okumayan (takılı) tarayıcı | 849,0 | 856,4 | 0,16 | 558 |
| gerçek SSE istemcisi | 850,4 | 865,0 | 0,18 | 0 |

Fark gürültü içindedir. Mutlak değer canlıdan yüksektir, çünkü sahte
mikrofon `sleep` ile tempo tutar.

### Deney modu: `python app.py --deney`

Katılımcılı deney için arayüzde **Deney** sekmesi açılır. Akış: katılımcı
kodu → bilgilendirme/onam → ses kontrolü → alıştırma (Y2, analize girmez)
→ A oturumu → mola → B oturumu → bitiş. Her katılımcı Y1 (`vad_only`) ve
Y5 (`context`) ile konuşur; sıra katılımcılar arasında dengelenir (AB/BA,
az kullanılan). Oturum ~5 dk: senaryo kartları, son 90 sn yönergesiz
serbest konuşma. Kartlar ne söyleneceğini değil NE ZAMAN tepki verileceğini
yazar; yalnızca asistan konuşurken ve cümlede en az 3 sn kaldığında çıkar.
İki oturumda aynı senaryo ve ayarlar; asistan 2-3 cümlelik cevap verir
(`prompts/deney_tr.txt`).

- Katılımcı ekranı sade: büyük durum yazısı, kart, ilerleme. Dalga, karar
  ve yöntem adı GÖSTERİLMEZ; deney açıkken diğer sekmeler ve API'leri kapalı
  (423). Araştırmacı denetimleri alttaki katlanır "Araştırmacı" bölümünde.
  "Deneyi kapat" sonrası oturumlar Oturumlar ekranında (kod + aşama) görünür.
- **Ekip denemesi** (kod `E01`...) ve **katılımcı** (kod `K01`...) ayrı.
  Katılımcı modu `.env`'de `ETHICS_APPROVAL` boşken başlamaz.
- Yarıda kesilirse (Ctrl+C, tarayıcı kapanması, çökme) kayıt bozulmaz:
  log satır satır şifreli eklenir, ses 30 sn'de bir şifreli ara kaydedilir.
  Aynı kodla açınca kaldığı adımdan devam: yarım adım "Yeniden yap" ya da
  "Eksik bırak". Eksik denemeler analize girmez.
- Ad saklanmaz, yalnızca kod. `durum.json` şifresizdir ama yalnızca kod,
  adım, sıra, zaman ve etik bilgisi içerir (metin/ses yok).

**Şifreleme ve parola.** Katılımcı ses ve logları `results/deney/<kod>/`
altında AES-256-GCM ile şifreli (`.jsonl.enc`, `.wav.enc`); anahtar
paroladan (scrypt) türetilir ve yalnızca bellekte durur: repoda, logda ya
da kayıt klasöründe saklanmaz (`kasa.json`'da yalnızca tuz ve doğrulama
değeri). İlk açılışta parola iki kez sorulur ve `ANLADIM` yazılması
istenir. **PAROLA UNUTULURSA KAYITLAR AÇILAMAZ: kurtarma yolu yoktur.**
Parolayı `.env`'e yazmayın (program reddeder); sormadan çalıştırmak için
yalnızca o kabukta `SDS_PAROLA` verin:

```bash
export SDS_PAROLA='...'      # macOS / Linux
$env:SDS_PAROLA = '...'      # Windows PowerShell
```

Etiketleme ve analiz araçları şifreli oturumu doğrudan açar (aynı parola):
`python tools/label_session.py K01-A-20270110_101500 --labeler ege`. Tek
dosyayı okumak için `python -m modules.secure_store <dosya.enc>`.
Katılımcı oturumlarının metinleri şifresiz CSV'lere (tekrar, dataset.csv)
yazılmaz.

**Katılımcıyı sil** (çekilme hakkı; parola gerekmez):

```bash
python tools/delete_participant.py K03
```

Önce silinecek klasör, dosyalar ve CSV satırları listelenir; kodu yeniden
yazmadan hiçbir şey silinmez. Toplu analiz çıktılarını sonra yeniden üretin.

**Etiket şüphesi.** Etiketlemede büyük harf (`B`/`S`/`D`) "emin değilim"
demektir (`suspicious=1`); `train_classifier.py --suspicious-weight 0.5`
(varsayılan) bu örneklere eğitimde düşük ağırlık verir.

### Son analiz: `tools/final_analysis.py`

```bash
python tools/final_analysis.py --model-dir results/models/<ad> --labeler ege
```

- H1 (çevrimdışı, oof.csv): Y3 ile Y5, geri bildirimlerde yanlış susma, kesin
  McNemar; ana test 750 ms (300/500 ek).
- H2 (canlı): katılımcı başına Y1 ile Y5 yanlış susma, eşleştirilmiş
  Wilcoxon; geri bildirimi olmayan katılımcı hariç tutulur ve listelenir.
- Farklar için bootstrap %95 aralık (canlıda katılımcı, çevrimdışında kaynak
  bazında; seed 0), makro F1, PR eğrisi altı alan, gecikme medyan/%95, kappa.
- Hedef kontrolü: yanlış susmada göreli >= %50 azalma, yakalama >= %85.
- Çıktı `results/analysis/<ad>/`: CSV'ler, 300 dpi PNG'ler, `ozet.md`.
  Metinli hata dökümü (sınıf, ilk kelime, süre, bağlam, ASR farkı) katılımcı
  verisinde şifreli: `hata_dokumu.csv.enc`.
- Az örnekte "yetersiz veri" yazar, p değerini anlamlılık olarak sunmaz.
- Yapay veri (`--yapay`, `yapay*` etiketleyici, `YAPAY` etik bilgisi)
  her çıktıda "YAPAY VERİ" diye işaretlenir.

**Yapay uçtan uca deneme** (gerçek katılımcı değil): sahte donanımlı gerçek
sunucuda 8 yapay katılımcı HTTP API ile deneyi yürür, yapay etiket ve yapay
oof üretilir, analiz çalışır:

```bash
python tests/e2e/yapay_deney.py <boş_klasör> --kisi 8 --sure 24
```

**Tarayıcıyla gerçek tıklama denemesi** (headless Chrome, CDP; Chrome yolu
`CHROME` ortam değişkeniyle değiştirilebilir):

```bash
cd tests/unit && python deney_sahte_sunucu.py 8790 <klasör>/deney 20   # ayrı terminal
node tests/browser/deney_tikla.js 8790 <görüntü_klasörü> 1280 720
```

## 5. Oturum çıktıları

Her oturum için `results/sessions/<YYYYAAGG_SSDDss>` kökünde iki dosya
oluşur:

- **`<zaman>.jsonl`**: her olay zaman damgasıyla (`elapsed_s`) tek satır
  JSON. Olay tipleri: `session_start`, `state_change`, `vad_event`,
  `barge_in_decision`, `speech_end`, `asr_final`, `interrupt`,
  `llm_start`, `llm_sentence`, `response_latency`, `tts_start`,
  `tts_end`, `llm_error`, `turn_end`, `mic_overflow`,
  `worker_wait_slow`/`worker_wait_done` (önceki worker'ı bekleme 2 sn'yi
  aştıysa), `asr_error` (final ASR hata verdi; durum LISTEN'a döner),
  `interrupt_skipped` (kesinti kararı geldiğinde worker zaten bitmişti;
  kesinti sayılmaz), `session_end`.
  Yeni alanlar (eski alanlar korunuyor; araçlar eski loglarla da
  çalışır): `vad_event.audio_ms` (ses akışına göre ms), `vad_event.onset_ms`
  (yalnızca SPEECH_START: eşiği aşan ilk VAD penceresinin başı),
  `vad_event.utt`/`speech_end.utt`/`asr_final.utt` (konuşma numarası;
  final ASR artık worker'da geç gelebildiği için eşleme bununla
  yapılır), `barge_in_decision.state` ve `interrupt.state` (karar
  anındaki durum: `SPEAK` = gerçek barge-in, `THINKING` = ses çalmadan
  iptal), `session_end.interrupts_speak`/`interrupts_thinking`.
  `turn_end.reason`: `user` (kullanıcı kesintisi, THINKING'de iptal
  dahil), `shutdown` (Ctrl+C), `error` (LLM hatası) ya da `completed`;
  `turn_end.interrupted` yalnızca `reason == "user"` iken `true`
  (Ctrl+C kesinti sayılmaz).
  `response_latency` hâlâ SPEECH_END anından ölçülür (final ASR ve
  önceki worker'ı bekleme süresi dahil), eski loglarla karşılaştırılabilir.
  Karar olayları (asistan sesi ONSET anında fiilen çalıyorken başlayan
  konuşmalar):
  - `barge_in_decision.phase`: `speak` (strateji uygulanır), `thinking`
    (asistan sesi henüz başlamamıştı; `hook: "pre_audio"`, her
    stratejide hemen iptal) ya da `listen`.
  - `decision_window`: her pencere (300/500/750) için snapshot özeti
    (`voiced_ms`, `mean_prob`, `asr_text`, `asr_late`, `asr_reason`,
    asistan bağlamı; `asr_reason`: `late` = planlanan tiny pencere anında
    hazır değildi, `not_scheduled` = karar verildiği için planlanmadı --
    Y1'de hep böyle; bu pencereler "ASR yetişti" sayımına girmez)
    + stratejinin kararı, `selected`/`applied`, `compute_ms`.
  - `decision`: uygulanan karar; `decision_latency_ms` gerçek ses
    başlangıcından (onset) karara kadar, `compute_ms` yalnızca hesap.
    **Neyi ölçer:** başlangıç = `onset_ms`'in duvar saati karşılığı
    (mikrofon callback'ine geliş zamanından geriye sayılır; cihazın giriş
    gecikmesi DAHİL DEĞİL, bkz. `session_start.input_latency_s`); bitiş =
    ana thread'in kararı uyguladığı an (ses kesilmeden önce; kesinti süresi
    ayrıca `interrupt.cutoff_ms`). Arada pencere süresi (ör. 750 ms),
    pencere sonunu taşıyan chunk'ın gelmesini bekleme (en fazla bir chunk),
    ana döngünün o chunk'ı işleme gecikmesi ve `compute_ms` vardır --
    yani sistemin gerçek tepki süresidir, saf hesap süresi değil.
    `decision_window.latency_ms` aynı başlangıçtan o pencerenin
    değerlendirildiği ana kadardır.
  - `decision_asr`: karar tiny'sinin her denemesi (başlama/bitiş,
    `transcribe_ms`, metin, `no_speech_prob`, `avg_logprob`,
    `windows_in_time`); `asr_busy`: tiny o an çalıştırılamadı.
    **Neyi ölçer:** `start_s`/`end_s` oturum başından saniye (`elapsed_s`
    ile aynı taban); `start_s` deneme thread'inin çalışmaya başladığı an
    (thread başlatma gecikmesi hariç), `end_s` `transcribe_decision()`
    döndüğü an; `transcribe_ms = end_s - start_s` model çağrısının yanında
    kilit denemesini ve Python/thread yükünü de içerir. Satırın kendi
    `elapsed_s`'i loglandığı an (konuşma kapanınca), bitiş anı değil.
    `windows_in_time` sonucun pencerenin duvar saati anında bitmiş olup
    olmadığıdır (`end_s` <= pencere anı). Ctrl+C
    anında süren konuşmanın denemeleri de kapanışta yazılır (sonucu
    gelmemişse `unfinished: true`, `end_s: null`).
  - `assistant_finished`: asistan karardan önce sustu; konuşma normal
    tur oldu, karar sayılmaz. `invalid_decision`: strateji karar
    penceresinde INTERRUPT/IGNORE dışında bir şey döndü (INTERRUPT
    uygulanır).
  - `session_start.input_latency_s`/`output_latency_s`: mikrofon ve
    hoparlör stream'inin bildirdiği gecikme (sn). Onset fazı callback
    zamanlarıyla belirlendiği için bu gecikmeleri içermez; sınırdaki
    konuşmaları sonradan düzeltmek için kaydedilir.
  - `session_start` ilk mikrofon chunk'ından sonra yazılır ve tekrar
    oynatma için oturumun ayarlarını taşır: `decision_windows_ms`,
    `barge_in_decision_window_ms`, `barge_in_decision_lead_ms`,
    `decision_asr_at_ms`, `decision_asr_preroll_ms`,
    `barge_in_min_duration_ms`, `vad` (threshold/min_speech_ms/
    min_silence_ms), `asr` (modeller, cihaz, compute_type ...),
    `git_commit`, `sample_rate`, `chunk_samples` ve ses/log hizası:
    `mic_wav_offset_samples`/`mic_wav_offset_s` (mikrofonun ilk örneğinin
    WAV sol kanalındaki yeri) ve `wav_epoch_offset_s` (WAV'ın 0. örneğinin
    log saati). Eski loglarda bu alanlar yoktur; araçlar varsayılana düşer.
  - Canlı asistan zaman çizelgesi (faz/bağlam için): `tts_start.utt`/
    `sound_start_s` (sesin fiilen başladığı an)/`duration_ms`,
    `tts_end.played_ms`/`completed`, `turn_timeline` (turun başlangıç ve
    bitişi), `interrupt.interrupt_at_s`. `interrupt.counted_as`: `"SPEAK"`
    gerçek barge-in, `"THINKING"` asistan sesi başlamadan iptal (pre_audio
    dahil; `interrupt.state` kilit altındaki durumdur, tek başına yetmez).
  - `sound_start_timeout`: play()'den sonra 0.5 sn'de ses başlamadı;
    cümle başlangıcı olarak o an kullanıldı (önceki cümlenin ses anı değil).
  - `interrupt.phase`, `session_end.decisions`/`decision_latency_median_ms`/
    `decision_latency_p95_ms`/`asr_in_time`. Gecikme medyanı/%95
    yalnızca SPEAK'te verilen strateji kararlarından hesaplanır;
    `pre_audio_interrupts`/`pre_audio_latency_median_ms` asistan sesi
    başlamadan yapılan iptalleri ayrıca verir. `asr_in_time`
    (pencere başına `[yetişti, toplam]`) yalnızca karar verilen
    konuşmaları sayar (`assistant_finished` ve geri alınan kararlar hariç).
- **`<zaman>.wav`**: stereo, 16 kHz. **Sol kanal mikrofon** (kullanıcı,
  sürekli), **sağ kanal hoparlöre giden ses** (asistan, 16 kHz'e
  resample edilmiş); bir kesinti olduysa o cümlenin sesi kayıtta da tam
  kesinti anında kesilir.

Ayrıca `StreamingASR`, her konuşmanın ASR'a verilen tam sesini teşhis
amacıyla `results/debug/utt_<n>.wav` olarak kaydeder.

### `tools/plot_session.py` — zaman çizelgesi PNG'si

```bash
python tools/plot_session.py                      # en son oturum
python tools/plot_session.py 20261010_173408       # belirli bir oturum
python tools/plot_session.py --row-seconds 10      # satır başına 10 s
python tools/plot_session.py --start 55 --end 70 --out results/sessions/ornek_hihi.png
python tools/plot_session.py --title "Özel başlık"
```

Üst şerit kullanıcı konuşma aralıkları (final metin etiketiyle), alt
şerit asistan (TTS) konuşma aralıkları, kırmızı dikey çizgi kesintiler,
arka plan bandı LISTEN/THINKING/SPEAK durumları. Çıktı varsayılan olarak
`results/sessions/<zaman>.png`.

### `tools/check_session_sync.py` — ses/log hizalama kontrolü

```bash
python tools/check_session_sync.py                 # en son oturum
python tools/check_session_sync.py 20261010_173408
```

`<zaman>.wav` ile `<zaman>.jsonl`'i karşılaştırır: sağ kanalda her
`tts_start`'a en yakın ses başlangıcını, sol kanalda her
`SPEECH_START`'tan önceki sesi bulur. Sol kanalda sabit bir kayma
(işaretli ortalama sapma 100 ms'yi aşarsa) "HİZALAMA SORUNU" basar;
tekil olaylardaki dağılma (≤250 ms, enerji eşiği tespitinin doğal payı)
sadece uyarı olarak işaretlenir. Sadece `numpy` ve standart kütüphane
kullanır.

### Çevrimdışı tekrar, etiketleme, değerlendirme

Kayıtlı bir oturum (`.wav` + `.jsonl`) üzerinde stratejileri karşılaştırma
hattı: **tekrar oynat → kör etiketle → değerlendir**.

```bash
# 1) Tekrar: sol kanal canlıdaki chunk boyutuyla gerçek VAD'dan, aynı
#    DecisionEngine ve strateji sınıflarından geçer. Varsayılan ayarlar
#    session_start'tan (yoksa config.py'den); hepsi değiştirilebilir.
python tools/replay_session.py 20261225_171548
python tools/replay_session.py 20261225_120347 --lead 0 --asr-at 300 550
python tools/replay_session.py 20261225_171548 20261225_120347 \
    --strategy vad_only duration --window 500 750 --min-duration 600
python tools/replay_session.py 20261225_171548 --asr model --asr-latency-ms 150

# 2) Kör etiketleme (asistan konuşurken başlayan her kullanıcı sesi)
python tools/label_session.py 20261225_171548 --labeler ege

# 3) Değerlendirme
python tools/evaluate.py
python tools/evaluate.py --labeler ege
```

- **Tekrar** (`results/replay/<oturum>__<strateji>__w<W>_lead.._asr.._min.._<kaynak>.csv`):
  her kullanıcı sesi için faz, uygulanan karar, karar gecikmesi (onset'ten,
  sanal saat), `voiced_ms`, ASR metni/nedeni, her pencerenin kararı ve
  canlı kararla karşılaştırma. Tekrar ve canlı konuşmalar onset'ten BİRE
  BİR eşleşir (en yakın, en fazla 32 ms fark); eşleşmeyenler iki yönde de
  en yakın farkla uyarılır. Ekranda ayrıca saat kontrolü ve canlıyla
  aynı/farklı kararlar.
  - Hiza: `session_start.mic_wav_offset_samples`, yoksa sol kanalın
    başındaki tam sıfır örnekler.
  - Sanal saat: ana döngü gecikmesi 0 kabul edilir; sonuç makinenin
    hızına bağlı değildir ve aynı komut birebir aynı çıktıyı verir.
  - `--asr log` (varsayılan): kayıttaki `decision_asr` metni ve zamanları
    (kayıtta olmayan ASR anı planlanmamış sayılır); `--asr model`: tiny,
    beam 1, temperature=0, max_new_tokens (canlıdaki çağrı), hazır olma anı başlangıç + `--asr-latency-ms` (ölçülen süre bunun 1,5 katını aşarsa UYARI);
    `--asr none`.
  - Açık döngü: tekrar edilen stratejinin kararı asistanı değiştirmez.
    Özgün oturumda asistan, denenen pencerenin kesim anından önce
    susturulduysa örnek **truncated** işaretlenir (bağlam artık gerçek
    değil); değerlendirmede ayrı gösterilir.
- **Etiketleme** (`results/labels/<oturum>_<ad>.csv`): onset'in 3 sn
  öncesinden 2 sn sonrasına iki kanal birlikte çalar; `b` geri bildirim,
  `s` söz kesme, `d` diğer, `x` belirsiz, `r` tekrar çal, `g` geri al,
  `q` çık. Sistemin kararı gösterilmez; asistanın onset'ten sonra susması
  kararı duyuracağı için **sağ kanal onset'te kısılır** (`--full-right`
  ile tamamı çalar). Her etiket hemen yazılır; aynı komut kaldığı yerden
  devam eder.
- **Değerlendirme** (`results/eval/evaluation.csv`): strateji/ayar başına
  yanlış susma oranı (geri bildirimde INTERRUPT), söz kesme yakalama
  oranı, diğer seslerde susma (x/n ve %95 Wilson aralığı), karar
  gecikmesi medyan/%95 iki ayrı sütunda: **replay gecikmesi** (onset'ten
  kesim anına; kesim anı, ana döngü gecikmesi hariç) ve **canlı gecikme**
  (canlı `decision_latency_ms`, ana döngü gecikmesi dahil; yalnızca canlıda
  aynı stratejiyle kaydedilmiş oturumlar). Raporda canlı gecikme
  kullanılır. Belirsizler ve karar verilmeyenler oranlara
  girmez; tümü ve truncated hariç ayrı satırlar. Etiketli olup o ayarın
  tekrarında SPEAK satırı olmayan örnekler düşürülmez: sayısı ve
  kimlikleri (`n_labels_missing`, `labels_missing`) yazılır. Tekrar,
  oturumda `mic_overflow` varsa ya da ses/log saat farkı (vad_event log
  zamanı - ses saati) 100 ms'yi aşarsa uyarır (`session_warnings`);
  evaluate o oturumu `flagged_sessions`'ta işaretler. Y2 (`duration`) için eşik,
  pencerede ulaşılabilecek en büyük sesli süreden (kesim - onset =
  max(W - lead, SPEECH_START - onset)) büyükse "eşik ulaşılamaz" yazılır
  (ör. lead 30, eşik 600: W300 ve W500'de her karar IGNORE). İki etiketleyici varsa
  uyuşan etiketler kullanılır ve Cohen kappa (`evaluation_kappa.csv`)
  hesaplanır.

### Yönergeli kayıt: `tools/collect_session.py`

LLM yok: asistan `data/prompts/klinik_metinler.txt` içindeki 42 hazır klinik
metni (3-5 cümle, bilgi + soru karışık) TTS ile kesintisiz okur. Rastgele
anlarda ekranda büyük bir yönerge çıkar; yalnızca NE YAPILACAĞI yazılır:

| Yönerge | Etiket | Not |
|---|---|---|
| GERİ BİLDİRİM VER | backchannel | bilgi ve soru cümlelerinde |
| SÖZÜ KES | interruption | bilgi ve soru cümlelerinde |
| SORUYU CEVAPLA | interruption | yalnızca soru cümlesinin hemen ardından, asistan devam ederken |
| ÖKSÜR ya da SES ÇIKAR | other | |

- Kayıt stratejisi `never`: asistan hiç susmaz (örnekler truncated olmaz).
- Yönergeden sonraki 3 sn içinde başlayan ilk ses o yönergeye bağlanır;
  ses çıkmayan (`no_response`), yönerge anında zaten konuşulan (`overlap`)
  ve asistan o an çalmıyorken (`not_speaking`) yönergeler ayrı sayılır.
- `x` + Enter son örneği geçersiz sayar, `q` + Enter bitirir.
- Yönergeden sonra asistan AYNI metinde en az 3,5 sn daha konuşur (cümleler
  arası kısa boşluklar SPEAK kuralıyla sayılır; metinler arası 0,6 sn boşluk
  sayılmaz, çünkü orada tur biter). 20261225_215525'te 3 tepki bu boşluğa
  düştüğü için kullanılamamıştı.
- Varsayılan 24 yönerge, türler eşit (her biri 6). Gerçek TTS süreleriyle
  plan ~6 dk (100 seed medyanı 6,0 dk; seed'e göre 3,8-8,6). Başlamadan
  önce tahmini süre ve tür sayıları yazılır. GERİ BİLDİRİM ve SÖZÜ KES her
  zaman hem soru hem bilgi cümlesinde çıkar (türün son yönergesi, eksik
  bağlama ayrılır). Yönergeler arası en az 6 sn; `--seed` metin sırasını ve
  yönerge planını tekrarlanabilir yapar.
- Çıktı: `results/sessions/<oturum>.jsonl` + `.wav` (replay ile çalışır;
  `cue_shown` / `cue_resolved` / `cue_invalidated` olayları) ve
  `results/labels/<oturum>_yonerge.csv` (etiketleyici `yonerge`, ek sütunlar
  `cue_id`, `cue_type`).
- Tepki yeri dengesi: her yönergenin hedef cümlesi ve dilimi (erken / orta /
  geç, cümle süresinin %10-30 / %40-60 / %70-90'ı) var; yönerge, tepki ~1,5 sn
  sonra (20261225_215525 medyanı) o dilime düşecek anda gösterilir. Dört türde
  dilim kotaları eşit; geri bildirim / söz kesme / ses en az üçte bir soru
  cümlesinden sonra. Oturum sonunda GERÇEKLEŞEN tür x dilim tablosu ekrana ve
  loga (`cue_position_table`) yazılır; türler arasında dilim payı > 34 puan ya
  da cümle başından medyan > 800 ms farklıysa UYARI.

```bash
python tools/collect_session.py --seed 1      # kulaklık takılı
```

### Özellikler: `modules/features.py`

`extract(snapshot)` karar snapshot'ından (kesim anına kadar) özellik çıkarır;
`compute_ms` hesap süresidir. Gruplar: akustik (voiced_ms, VAD özetleri,
onset öncesi 500 ms'lik gürültü tabanına göre enerji dB ortalama/en
yüksek/eğim, 25 ms çerçevede otokorelasyon F0 ortalama/eğim/sesli oran), ASR
(metin var mı, kelime sayısı, no_speech_prob, avg_logprob, ilk 3 kelimenin
onay/durdurma/itiraz/soru sözlük grubu), bağlam (current/prev_is_question,
söylenen kelime, cümle başından geçen ms; cümlenin toplam uzunluğu YOK).
Eksik değer NaN. `python modules/features.py` örnek çıktı verir.

### Sınıflandırıcı eğitimi: `tools/train_classifier.py`

Y3 = akustik + ASR, Y5 = Y3 + bağlam (aradaki tek fark bağlam). LightGBM, 3
sınıf, her pencere (300/500/750) için ayrı model, sabit seed, küçük ağaçlar
(derinlik 3, 7 yaprak, 100 tur, dengeli sınıf ağırlığı).

- Veri: etiketli oturumlar `never` stratejisiyle tekrar oynatılır; her
  pencerenin snapshot'ından `features.extract`. Yalnızca SPEAK, truncated
  olmayan, etiketli konuşmalar. Karar tiny'si varsayılan olarak bu makinede
  çalışır (`--asr model`; yönergeli kayıtta ASR logu yok).
- Değerlendirme oturum bazında (LOSO). INTERRUPT eşiği, modelin eğitildiği
  örneklerin kendi olasılıklarından DEĞİL, eğitim verisinin out-of-fold
  olasılıklarından: eğitimde >= 3 oturum varsa oturum bazlı iç çapraz
  doğrulama (`threshold_source: session_cv`), daha azsa sınıf dengeli 5 katlı
  (`stratified_5fold`). Yakalama >= %85 olacak en yüksek eşik. Model (LOSO
  katı ve son model) eğitim verisinin tamamıyla kurulur. compare_methods
  LOSO tahminlerini ve eşiklerini bu yolla alır.
- 100'den az örnek ya da 3'ten az oturum: çalışır, belirgin UYARI basar ve
  `meta.json`'a yazar.
- Oturum seçimi: `--exclude <oturum> ...`; 10'dan az geçerli örneği olan
  oturumlar varsayılan olarak dışarıda kalır ve adı yazılır
  (`--min-session-samples`).
- Alt kümeler: her model `all` ve `no_answer` (SORUYU CEVAPLA yönergeleri hem
  eğitimden hem testten çıkarılmış) için ayrı eğitilir.
- `--drop-features energy`: enerji özellikleri olmadan ek varyant
  (`no_energy`); gerçek kayıtta söz kesmeler geri bildirimden ~15 dB yüksek,
  model yalnızca ses seviyesini ezberleyebilir. `--drop-features position`:
  konum özellikleri (`ctx_ms_since_sentence_start`, `ctx_spoken_words`) olmadan
  ek varyant.
- `--exclude-features` (varsayılan `auto`): verilen grupları TÜM modellerden
  çıkarır; `auto` yönergeli veride (`cue_type`'lı etiketler) `position`'u
  çıkarır, doğal veride hiçbirini; `none` hiçbirini. `meta.json`
  `excluded_groups`; canlı sistem özellik listesini meta'dan okur.
- Kestirme denetimi: her bağlam özelliği tek başına geri bildirim / söz
  kesmeyi ne kadar ayırıyor (ROC-AUC, pencere başına); |AUC-0,5| > 0,3 ise
  "olası kestirme" uyarısı (modelde olmayan özellikler "modelde yok" notuyla).
  `meta.json` `shortcut_audit`, `shortcut_warnings`. Y5 sonucu yorumlanmadan
  önce bakılması zorunlu.
- Örnek ağırlığı: etiketlemede büyük harf (B/S/D) şüpheli;
  `--suspicious-weight` (varsayılan 0,5).
- Çıktı `results/models/<ad>/`: `meta.json` (özellik listesi, FEATURE_VERSION,
  `features.py` kaynak özeti, ayarlar, veri özeti, eşikler, özellik önemleri),
  `y3_w300.txt` ..., `dataset.csv`, `build.json`, `oof.csv`. Yüklerken
  (`load_models`) özellik listesi/sürümü ya da `features.py` farklıysa açık hata.
- LightGBM ayrı bir Python sürecinde eğitir (`--from-dataset`): torch
  (silero) ile aynı süreçte iki OpenMP kopyası yüklenir, macOS'ta süreç çöker.
- macOS: `brew install libomp` gerekebilir (lightgbm tekerleği Homebrew
  libomp'a bağlı).

```bash
python tools/train_classifier.py --labeler yonerge --name yonerge1
```

### Y4 dil modeli hakemi: `modules/llm_judge.py` (yalnızca çevrimdışı)

Girdi: asistanın önceki cümlesi, o ana kadar söylediği ve kullanıcının 750 ms
penceresindeki tiny metni (metin yoksa istemde açıkça "METİN ÇIKARILAMADI"
yazar). Çıktı yalnızca `backchannel` / `interruption` / `other`. Mevcut
Ollama ayarları (gemma3:4b), temperature 0, `num_predict` 8. Geçersiz çıktı
(`invalid`, ham metin saklanır) ve hata (`error`, önbelleğe alınmaz) ayrı
sayılır, bir sınıfa atanmaz. Yanıt süresi gerçek HTTP süresidir (önce bir
ısınma isteği); karar gecikmesi = pencere kesimi + yanıt süresi. Önbellek:
`results/llm_cache/llm_judge.jsonl` (önbellekten gelen sonuç ilk ölçülen
süreyi taşır). `compare_methods.py --y4` W750 tablosuna Y4 satırını ekler
ve örnek başına sonuçları `<ad>_y4.csv`'ye yazar.

### Saf Python ağaç modeli: `modules/tree_model.py`

Canlı sistem ve replay lightgbm'i import ETMEZ (torch ile aynı süreçte
çöker). Eğitim her modeli `model_to_string()` metninden JSON'a aktarır
(`<anahtar>.json`; `dump_model` eşiklerin son hanesini kaybettiği için
kullanılmaz); `TreeModel.predict_proba` yalnızca numpy ile tahmin eder.
LightGBM'in sayısal bölme kuralı birebir: NaN yalnızca `missing_type` NaN
ise default yöne, diğerlerinde 0; `missing_type` Zero'da |x| <= 1e-35f
default yöne; yoğun satırda |x| <= 1e-35f değerleri 0 (1e-35f float32
sabiti). Testte LightGBM ile fark 0 (4 ayar, her biri 4400+ satır; eşiklerin
tam kendisi ve bir ulp yanı dahil). `load_model_dir()` meta kontrolünü yapar.

### Tek komut: `tools/train_and_compare.py`

```bash
python tools/train_and_compare.py              # results/compare/yonerge_tumu_ozet.md
python tools/train_and_compare.py --name yonerge_aralik --y4
```

- `results/labels/*_yonerge.csv` olan ve `.jsonl` + `.wav`'ı bulunan tüm
  oturumları bulur; eksik dosyalı/etiketsiz olanları adıyla yazar.
- `train_classifier` (enerjili + enerjisiz); 10'dan az geçerli örnekli
  oturumlar dışarıda (adı ve sayısı özette).
- En az 2 oturum kaldıysa `compare_methods` (LOSO); tek oturumda
  karşılaştırma yapılmaz, başarı oranı yazılmaz.
- Tek sayfalık özet: az veri UYARILARI, W750 tablosu (yanlış susma, yakalama,
  ROC-AUC; tümü ve SORUYU CEVAPLA hariç; enerjili ve enerjisiz), eşik kaynağı,
  tam raporun yolu. Her adım ayrı süreçte (torch ve LightGBM ayrı).

### Demo modeli (`demo4`): yalnızca demo, başarı ölçüsü değildir

Tek yönergeli oturumdan (20261225_215525) eğitilir; enerjili ve enerjisiz
(`--drop-features energy`) varyantlar. **Konum özellikleri
(`ctx_ms_since_sentence_start`, `ctx_spoken_words`) modelde YOK**: yönergeli
veride `--exclude-features auto` bunları tüm modellerden çıkarır (meta.json
`excluded_groups`). Sebep, kestirme denetimi: bu kayıtta geri bildirimler
cümle başına, SORUYU CEVAPLA cümlenin ilerisine düştü; iki özellik tek
başına geri bildirim / söz kesmeyi AUC 0,83-0,88 ile ayırıyor (W500/W750)
ve `demo2` "cümlenin ilerisi = sus" öğrenmişti. Özellikler kodda durur;
doğal veride kullanılır. Tek oturumla çapraz doğrulama yapılamadığı için
başarı oranı yazılmaz; eşikler sınıf dengeli 5 katlı out-of-fold
olasılıklardan seçilir. `meta.json` (`note`) ve `BILGI.md` bunu söyler.
Başka oturumlarda (eğitimde KULLANILMAMIŞ) denemek için:

```bash
python tools/train_classifier.py 20261225_215525 --labeler yonerge --name demo4 --demo --drop-features energy
python tools/train_classifier.py 20261225_120347 20261225_171548 --labeler ege --dataset-only \
    --out results/datasets --name ege_eski --min-session-samples 1
python tools/compare_methods.py results/models/demo4 --apply results/datasets/ege_eski
```

`--apply` test oturumları eğitimde de varsa hata verir; çıktı
`results/compare/demo4__ege_eski.md`, `.csv` ve örnek başına `_samples.csv`.

**20261225_120347 ve 20261225_171548'deki 14 örnek artık görüldü (demo1,
demo2, demo3 ve demo4 sonuçları bunlara bakılarak incelendi); nihai test kümesi
olarak kullanılmayacak.** Hiçbir ayar bu 14 örneğe göre seçilmedi. Yalnızca
tanı (W750, aynı 14 örnek): demo4'te (demo3 gibi) Y3 ve Y5 aynı, yanlış
susma 1/7, yakalama 6/7; demo2'de Y5 yanlış susma 4/7 idi.

demo4 = demo3 + `asr_repeat` özelliği, eğitim verisindeki tiny metinleri
`max_new_tokens` sınırıyla (FEATURE_VERSION 2). `features.py` değiştiği için
`demo1`/`demo2`/`demo3` bu kodla yüklenmez.

### Y3/Y5 canlıda: `BARGE_IN_STRATEGY=acoustic|context`

- Model `BARGE_IN_MODEL_DIR`'den (`tree_model` JSON'u; lightgbm import
  edilmez), özellikler `features.extract` ile, aynı snapshot'tan.
- Her pencerede tahmin; INTERRUPT yalnızca P(interruption) >= modelin eşiği,
  backchannel ve other IGNORE. Uygulanan pencere `BARGE_IN_DECISION_WINDOW_MS`;
  SPEECH_END ile erken karar verilirse beklenen pencerenin modeli.
- Log: `decision_window` ve `decision` olaylarında `strategy_details`
  (sınıf olasılıkları, eşik, `feature_ms`, `predict_ms`); `session_start`'ta
  `model_dir`, `model_variant`, `model_note`, `model_thresholds`.
- Replay: `--strategy acoustic context --model-dir <klasör>`; CSV'de `model`,
  `p_interruption`, `model_threshold`. evaluate `model`'i ayarın parçası
  sayar. `compare_methods --apply` aynı ağaç modelini kullanır; testte replay
  ile pencere kararları birebir aynı.

### Yöntem karşılaştırması: `tools/compare_methods.py`

Başlık: **"Tek konuşmacı, yönergeli veri: yalnızca hat denemesi"**. Aynı
örneklerde (`dataset.csv` + `oof.csv`) Y1, Y2, Y3, Y5; pencere başına:

- yanlış susma (geri bildirimde INTERRUPT), yakalama (söz kesmede
  INTERRUPT), "other"da susma: x/n ve %95 Wilson;
- makro F1 (INTERRUPT/IGNORE; Y3/Y5 için ayrıca 3 sınıf);
- karar gecikmesi (yakalanan söz kesmelerde medyan/p95): Y1 SPEECH_START,
  Y2 kesim, Y3/Y5 kesim + `compute_ms` + tahmin süresi (ana döngü gecikmesi
  hariç; canlı ölçüm değil);
- Y2 eşiği Y3/Y5 ile aynı oturum ayrımıyla (LOSO) yalnızca eğitim
  oturumlarında seçilir (yakalama >= %85 olan en yüksek eşik);
- Tanı: eşikten bağımsız ayırma gücü, ROC-AUC (söz kesme / diğer sınıflar;
  Y2 için voiced_ms, Y3/Y5 için P(interruption); örnek sayılarıyla),
  enerjili ve enerjisiz bölümlerde ayrı. Örnek başına P(interruption):
  `oof.csv`; `--apply` raporunda tablo ve `_samples.csv` (her varyant).
- Y3-Y5: geri bildirimlerde kesin McNemar testi ve en önemli özellikler
  (gain).
- Her tablo iki kez: tümü ve SORUYU CEVAPLA hariç; `--drop-features energy`
  ile eğitildiyse enerjili ve enerjisiz ayrı.
- Y2 iki satır: "öğrenilen" (LOSO eşik) ve "sabit" (600 ms, canlı Y2).
- Ek tablo: soru bağlamındaki (karar anında `ctx_prev_is_question` ya da
  `ctx_current_is_question` = 1) geri bildirimlerde Y3 ve Y5'in yanlış susması.

Çıktı `results/compare/<ad>.md` ve `.csv`. Model kodla uyuşmuyorsa açık hata.

```bash
python tools/compare_methods.py results/models/yonerge1
```

## 6. Testler ve ölçüm araçları

| Script | Ne ölçer | Çalıştırma | Çıktı |
|---|---|---|---|
| `tests/unit/` | Donanımsız ve modelsiz unit testler (standart `unittest`; mikrofon/hoparlör/whisper/Ollama/piper sahte): kesinti yarışı, IGNORE/WAIT, bloklamayan final ASR, geçmiş sırası, `onset_ms`, `vad_only`, karar pencereleri, çevrimdışı tekrar/etiketleme/değerlendirme (sentetik WAV+JSONL) | `python -m unittest discover -s tests/unit -v` | sadece konsol (loglar geçici klasöre) |
| `tests/unit/ui_latency_bench.py` | Arayüz açık/kapalı karar gecikmesi ve kuyruk beklemesi (sahte donanım, gerçek zamanlı tempo; kapalı / açık / takılı tarayıcı / gerçek SSE) | `cd tests/unit && python ui_latency_bench.py 10` | Markdown tablo (konsol) |
| `tests/e2e/yapay_deney.py` | YAPAY katılımcılarla uçtan uca deney → etiket → `final_analysis` (sahte donanımlı gerçek sunucu, HTTP) | `python tests/e2e/yapay_deney.py <klasör>` | `<klasör>/analiz/` (YAPAY VERİ işaretli) |
| `tests/browser/deney_tikla.js` | Deney ekranında headless Chrome ile gerçek tıklama: başlat, durdur, yarıda kes, devam, sekme, yenileme | `node tests/browser/deney_tikla.js <port> <klasör> 1280 720` | ekran görüntüleri + GEÇTİ/KALDI |
| `tests/test_mic.py` | Mikrofon izni/çalışırlığı (3 sn kayıt, maks. genlik) | `python tests/test_mic.py` | `test_mic.wav` (repo kökü) |
| `tests/test_vad_guided.py` | VAD'ı yönlendirmeli senaryolarla (sessizlik, normal cümle, arada duraklama, "hı hı", vuruş sesi) test eder | `python tests/test_vad_guided.py` | `results/vad_test.txt` |
| `tests/test_asr_offline.py` | Eski (streaming olmayan) TTS→ASR tek seferlik transcribe, RTF | `python tests/test_asr_offline.py` | sadece konsol |
| `tests/asr_latency.py` | `tiny`/`base`/`small` whisper modellerinin 3 farklı ses uzunluğunda (~0.5/1.5/4 s) transcribe gecikmesi, sabit maliyet hipotezi | `python tests/asr_latency.py` | `results/asr_latency.txt` |
| `tests/compare_llm.py` | `LLM_COMPARE_MODELS` modellerini aynı sorularla karşılaştırır (TTFT, ilk cümle süresi, token/s); gemma3:4b'yi ayrıca "bilgi kartı" promptuyla dener | `python tests/compare_llm.py` | `results/llm_comparison.txt` |
| `tests/benchmark.py` | TTS, ASR, LLM, SpeakerOut'un tamamını tek seferde ölçer (RTF, WER, TTFT, kesinti gecikmesi), makine bilgisiyle | `python tests/benchmark.py` | `results/benchmark_<makine>.txt` |

## 7. Ayarlar (`.env`)

`cp .env.example .env` ile kopyalanıp düzenlenir; `config.py` her
değişkeni okuyup `SETTINGS` nesnesine toplar (varsayılanlar Mac/CPU
içindir). Öne çıkan değişkenler:

| Değişken | Varsayılan | Anlamı |
|---|---|---|
| `SAMPLE_RATE` | `16000` | Ses I/O örnekleme hızı (Hz). |
| `AUDIO_CHUNK_MS` | `20` | Mikrofon okuma / hoparlör çalma chunk boyutu (ms). |
| `VAD_THRESHOLD` | `0.5` | silero-vad konuşma olasılığı eşiği. |
| `VAD_MIN_SPEECH_MS` | `250` | Konuşma olarak sayılması için gereken minimum süre (SPEECH_START gecikmesi). |
| `VAD_MIN_SILENCE_MS` | `500` | SPEECH_END için gereken minimum sessizlik süresi. |
| `ASR_MODEL_SIZE` | `small` | `StreamingASR.finalize()` (kesin metin) için whisper modeli. |
| `ASR_PARTIAL_MODEL` | `tiny` | Konuşma sürerken ara metin için kullanılan (daha hızlı) whisper modeli. |
| `ASR_DEVICE` | `cpu` | `cpu` (Mac) / `cuda` (Windows + NVIDIA GPU). |
| `ASR_COMPUTE_TYPE` | `int8` | `int8` (CPU) / `float16` (GPU). |
| `ASR_CPU_THREADS` | `4` | Whisper modeline verilen CPU thread sayısı. |
| `ASR_PARTIAL_INTERVAL_MS` | `500` | Konuşma sürerken kaç ms'de bir yeni ara metin üretilir. |
| `ASR_PARTIAL_MAX_NEW_TOKENS` | `16` | Ara metin ve karar tiny'sinin en fazla token sayısı ("Hıhıhı..." döngüsünü keser; final'e uygulanmaz). `0`: sınır yok. |
| `DATA_DIR` | `data` | Veri hattının klasörü (`sources.csv`, ham ses, ara çıktılar). Ses ve metin git DIŞI. |
| `DATA_DIARIZATION_MODEL` | `pyannote/speaker-diarization-community-1` | Konuşmacı ayrıştırma hattı (yalnızca `--backend real`; Hugging Face'te koşullu erişim). |
| `DATA_ASR_MODEL` | `small` | Veri hattında kelime zaman damgalı metin (faster-whisper). |
| `DATA_HF_TOKEN_ENV` | `HF_TOKEN` | Hugging Face anahtarının OKUNDUĞU ortam değişkeninin adı (anahtarın kendisi `.env`'e yazılmamalı). |
| `CLOUD_CHECK_ENABLED` | `0` | Bulut ikinci kontrolünde gönderime izin (yine de `--send` ve sağlayıcı gerekir; varsayılan kuru çalıştırma). |
| `CLOUD_PRICE_IN_PER_M` / `CLOUD_PRICE_OUT_PER_M` | `0` | Tahmini maliyet için 1M girdi/çıktı token fiyatı (0: girilmedi). |
| `ASR_PREROLL_MS` | `500` | VAD'ın geç bildirdiği konuşma başlarını telafi eden sürekli ses tamponu. |
| `LLM_BASE_URL` | `http://localhost:11434` | Ollama sunucu adresi. |
| `LLM_MODEL` | `gemma3:4b` | Canlı diyalogda kullanılan model. |
| `LLM_TEMPERATURE` | `0.1` | Düşük sıcaklık = daha az uydurma, daha tutarlı cevap. |
| `LLM_TIMEOUT_S` | `30` | Ollama isteği zaman aşımı (sn). |
| `LLM_COMPARE_MODELS` | `qwen2.5:3b,qwen2.5:7b,gemma3:4b` | `tests/compare_llm.py`'nin karşılaştırdığı modeller. |
| `TTS_VOICE` | `tr_TR-dfki-medium` | piper Türkçe ses modeli adı. |
| `BARGE_IN_STRATEGY` | `vad_only` | Kesinti stratejisi: `vad_only` (Y1), `duration` (Y2), `acoustic` (Y3) ya da `context` (Y5). Y4 yalnızca çevrimdışı. |
| `BARGE_IN_MODEL_DIR` | `results/models/demo4` | Y3/Y5 model klasörü (`tools/train_classifier.py` çıktısı). Yoksa ya da kodla uyuşmuyorsa program açılışta hata verir; başka stratejiye geçmez. |
| `BARGE_IN_MODEL_VARIANT` | `full` | Model özellik varyantı (`full` ya da ör. `no_energy`). |
| `DECISION_WINDOWS_MS` | `300,500,750` | Loglanan karar pencereleri (onset'ten ms). |
| `BARGE_IN_DECISION_WINDOW_MS` | `750` | Kararın uygulandığı pencere (listede olmalı). |
| `BARGE_IN_DECISION_LEAD_MS` | `30` | Pencere W, onset+W-30'da değerlendirilir ve orada kesilir (log: `window_ms` nominal, `end_ms` gerçek kesim); SPEECH_START'tan önceye düşen kesim SPEECH_START anına çekilir. |
| `BARGE_IN_MIN_DURATION_MS` | `600` | Y2 eşiği (geçici). |
| `DECISION_ASR_AT_MS` / `DECISION_ASR_PREROLL_MS` | `300,520` / `200` | Karar tiny ASR'ının (beam 1, temperature 0.0) çalıştığı anlar ve onset öncesi eklenen ses. |
| `ETHICS_APPROVAL` | *(boş)* | Etik kurul onay bilgisi; boşken deneyin katılımcı modu başlamaz. |
| `EXPERIMENT_DIR` | `results/deney` | Şifreli deney kayıtları ve `kasa.json` (parola saklanmaz). |
| `EXPERIMENT_SESSION_S` / `EXPERIMENT_FREE_S` / `EXPERIMENT_PRACTICE_S` | `300` / `90` / `90` | A/B oturumu, sondaki serbest konuşma, alıştırma (sn). |
| `EXPERIMENT_CARD_MIN_REMAINING_S` | `3.0` | Kart yalnızca cümlede en az bu kadar kalmışsa çıkar. |
| `EXPERIMENT_CHECKPOINT_S` | `30` | Şifreli ses ara kaydı aralığı (sn). |
| `EXPERIMENT_METHODS` / `EXPERIMENT_PRACTICE_METHOD` | `vad_only,context` / `duration` | Karşılaştırılan iki yöntem (sıra dengelenir) ve alıştırma yöntemi. |
| `INPUT_DEVICE` / `OUTPUT_DEVICE` | *(boş)* | Belirli bir ses cihazı seçmek için (boşsa sistem varsayılanı). |

(Tam liste için `.env.example` dosyasına bakın; `python config.py` tüm
çözümlenmiş ayarları ekrana basar.)

## 8. Sınırlılıklar

- **Kulaklık zorunlu** — yankı giderme yok (bkz. Gereksinimler).
- Uygulanan stratejiler: **`vad_only`** (Y1) ve **`duration`** (Y2).
  Y2 kısa bir "dur"u kaçırır (beklenen zayıflık); kısa başlayıp uzayan
  konuşma ("hı hı ... dur bir şey soracağım") karar penceresinde kısa
  göründüğü için TAMAMEN yok sayılır.
- **Çevrimdışı tekrar** açık döngüdür (asistanın tepkisi değişmez) ve ana
  döngü gecikmesini 0 sayar: canlıda karar anı ile asistanın kendiliğinden
  susması arasında birkaç on ms'lik yarışlar (ör. `assistant_finished`)
  tekrarda farklı çıkabilir. Eski loglarda (bu alanlar eklenmeden önce)
  asistan zaman çizelgesi olay zamanlarından tahmin edilir ve WAV epoğu 0
  kabul edilir; kesilen cümlenin tam süresi oturumun karakter başına
  süresinden tahmindir. WAV 16-bit olduğu için VAD girdisi canlıdakinden
  nicemleme kadar farklıdır (denenen üç oturumda, 20261225_120347, _120635 ve _171548, tüm onset farkları 0 ms).
- 300 ms penceresinin kesimi (onset+270) SPEECH_START'tan (~onset+288-320)
  önceye düştüğü için pencere SPEECH_START anında, o ana kadarki sesle
  değerlendirilir (`end_ms` = SPEECH_START). onset+300'deki tiny bu
  pencereye ait değildir (`asr_reason: not_due`); 300 penceresi hiç ASR
  görmez ve "ASR yetişti" sayımına girmez.
- Partial ve karar tiny'si `temperature=0.0` ile çalışır (whisper'ın
  sıcaklık yedeğiyle yeniden denemesi kısa seslerde süreyi ~140 ms'den
  ~450 ms'ye çıkarıyordu); final (small) whisper varsayılanını korur.
- **Küçük LLM** (`gemma3:4b`) bazen "tek kısa cümle" kuralını bozabilir
  ya da yanlış/uydurma bilgi verebilir; `prompts/system_tr.txt` bunu
  azaltmaya çalışır ama garanti etmez.
- **ASR kısa/alçak seslerde zayıf**: 300 ms'den kısa ses hiç transcribe
  edilmez (halüsinasyonu önlemek için), "hı hı" gibi kısa ünlemler çoğu
  zaman anlamlı metne dönüşmez.
- **Yanıt gecikmesi** (SPEECH_END → asistanın ilk sesi) gerçek
  oturumlarda tipik olarak **~2.5–3.5 sn** civarında ölçüldü (bkz.
  `results/sessions/*.jsonl` içindeki `response_latency` olayları).

## 9. Sık karşılaşılan sorunlar

- **Mikrofon genliği 0 / "MİKROFON İZNİ YOK" uyarısı**: `tests/test_mic.py`
  bunu tespit eder. macOS'ta System Settings → Privacy & Security →
  Microphone; Windows'ta Ayarlar → Gizlilik ve güvenlik → Mikrofon
  bölümünden izin verin.
- **"Ollama'ya bağlanılamadı" hatası**: Ollama sunucusu çalışmıyor ya da
  model kurulu değil. `ollama serve` ile başlatın, `ollama pull
  gemma3:4b` ile modeli indirin (bkz. `modules/llm.py`).
- **piper-tts sürüm hatası**: `piper-tts` 1.4'ten eskiyse (özellikle
  macOS'ta derleme hatası verir) `modules/tts.py` açık bir `RuntimeError`
  fırlatır. Çözüm: `pip install --upgrade "piper-tts>=1.4"`.
- **Ctrl+C programı hemen kapatmıyor**: Whisper'ın gerçek bir transcribe
  çağrısı sürerken (saniyeler sürebilir) Python sinyali hemen işleyemez;
  çağrı bitince (`StreamingASR`/`Controller` zaten `daemon=True` thread'ler;
  Controller bitmemiş tüm worker'ları iptal edip toplam en fazla 5 sn
  bekler, ASR/hoparlör/logger'ı ancak ondan sonra kapatır; süre dolarsa
  uyarı basıp devam eder) birkaç saniye içinde temiz kapanır.
- **`HF_TOKEN` / Hugging Face uyarısı**: faster-whisper modelleri ilk kez
  indirirken `huggingface_hub` bir token uyarısı basabilir; genel
  (public) modeller için zararsızdır, işlevi etkilemez.
- **`torch.jit.load` / `FutureWarning` uyarısı**: `modules/vad.py`'nin
  yüklediği silero-vad modelinden gelir (kütüphane içi, zararsız).

---

## 10. Doğal veri hattı (`data_pipeline/`, İP1)

Herkese açık Türkçe konuşmalardan otomatik etiketli eğitim verisi ve elle
doğrulanacak test kümesi adaylarını üretir. Canlı sistemden ayrıdır: ayrı
bağımlılıklar (`data_pipeline/requirements-data.txt`), ayrı klasör (`DATA_DIR`).
Model/ağ isteyen her parça (pyannote, faster-whisper, silero/tiny, bulut dil
modeli) bir arayüzün arkasındadır ve sahte sürümü vardır (`--backend fake`):
testler ve yapay deneme model indirmez, Hugging Face'e girmez, API çağırmaz.

### Sıfırdan kurulum

```bash
git clone <depo> && cd Turkce-Full-Duplex-Sesli-Diyalog-Sistemi
python -m venv .venv-data
source .venv-data/bin/activate            # Windows: .venv-data\Scripts\activate
pip install -r requirements.txt -r data_pipeline/requirements-data.txt
# İsteğe bağlı: WAV dışı biçimler (mp3, m4a) için sistemde ffmpeg
# Gerçek konuşmacı ayrıştırma için (YALNIZCA --backend real):
#   1) huggingface.co'da DATA_DIARIZATION_MODEL modelinin kullanım koşullarını kabul edin
#   2) okuma anahtarını ortam değişkenine koyun:  export HF_TOKEN=...   (Windows: $env:HF_TOKEN="...")
#      Anahtar .env'e ya da depoya YAZILMAZ; kod yalnızca DATA_HF_TOKEN_ENV'in adını verdiği değişkeni okur.
```

`requirements-data.txt` bu makinede kurulup denenmedi (ağdan paket indirmek bu
çalışmanın kapsamı dışındaydı); pyannote 4.x ile torch<2.16'nın birlikte
çözülüp çözülmediği ilk kurulumda kontrol edilmeli.

### Klasör düzeni (`data/`, git dışında; yalnızca `data/sources.csv` ve `data/prompts/` izlenir)

```
data/sources.csv            kaynak listesi (şablon: data_pipeline/sources.example.csv)
data/raw/                   yerel ses dosyaları (İNDİRİCİ YOK: elle konur)
data/work/<kaynak>/         audio.wav, diarization.json, candidates.json, transcript.json,
                            labels_auto.json, vad.json, features.json
data/datasets/<ad>/         dataset.csv, build.json (train_classifier biçimi), audit.md/json
data/splits/<ad>.json       bölme planı     data/labels/  elle etiketler, kappa
data/cloud/<çalışma>/       requests.jsonl (kuru çalıştırma), estimate.json, review_priority.csv
data/share/<ad>.csv         paylaşım (bağlantı + zaman + etiket)    data/pilot/  pilot raporu
```

`sources.csv` sütunları: `source_id, url, kind, license, permission,
local_path, channels, notes`. **`permission` (izin durumu) yalnızca
`yazili_izin`, `acik_lisans`, `etik_kurul_onayi` (yapay denemede `yapay_veri`)
ile başlıyorsa işlenir; boş, "-", "izin yok", "beklemede" ve tanınmayan her
değer hiçbir adımda işlenmez.** `channels`:
konuşmacı başına ayrı kanal dosyaları (`;` ile), varsa pilot karşılaştırma yapılır.

### Akış

Her adım ayrı komuttur, tüm izinli kaynaklarda çalışır, hazır olanı atlar
(çıktıdaki girdi parmak izi); yarıda kalırsa aynı komut kaldığı kaynaktan
devam eder. Kod değişince eski çıktıyı yenilemek için `--force`.

```bash
python -m data_pipeline prepare                     # 16 kHz mono (+ ayrı kanallar)
python -m data_pipeline diarize --backend real      # pyannote 4.x, EXCLUSIVE OLMAYAN çıktı
python -m data_pipeline candidates                  # örtüşme + ana konuşmacının kısa duraksaması
python -m data_pipeline transcribe --backend real   # kelime zaman damgalı metin (DATA_ASR_MODEL)
python -m data_pipeline autolabel                   # zayıf denetim (aşağıda)
python -m data_pipeline features --backend real     # canlıyla AYNI özellik kodu
python -m data_pipeline dataset --name dogal1       # + kestirme denetimi (audit.md)
python tools/train_classifier.py --from-dataset data/datasets/dogal1   # eğitim (ayrı, torch'suz süreç)
python -m data_pipeline split --name b1             # kaynak bazında bölme, test koşulları
python -m data_pipeline label --labeler ege --split b1     # kör elle etiketleme (test örnekleri)
python -m data_pipeline kappa --labelers ege ortak  # >= 100 ortak örnek
python -m data_pipeline dataset --name test1 --labels ege --split b1 --part test
python -m data_pipeline cloud --run r1              # KURU ÇALIŞTIRMA: gidecek metin dosyaya, maliyet tahmini
python -m data_pipeline cloud-compare --run r1      # (yanıt varsa) anlaşmazlıklar öncelikli liste
python -m data_pipeline share --name paylasim1 --labels ege
python -m data_pipeline pilot --backend real        # ayrı kanallı kaynakta temiz x karışık
```

- **Otomatik etiket** (`autolabel.py`; etiket geleceğe bakabilir): ilk konuşan
  sürdürürse `backchannel`, söz geçerse (dinleyici ana konuşmacının son
  sesinden sonra >= 1 sn konuşur) `interruption`; `other` için dinleyici
  parçasının metni BOŞ **ve** `no_speech_prob >= 0,6` birlikte gerekir (yüksek
  olasılık tek başına yetmez; metin boş/olasılık düşükse `unclear`).
  `backchannel`'da > 1 sn örtüşme ya da >= 6 dB enerji artışı `suspicious`:
  eğitimde ağırlık 0,5, öncelikli incelenir. Karışık seste örtüşmede ana
  konuşmacının sözleri de dinleyici parçasının metnine girer; `other` bu yüzden
  çoğunlukla duraksama adaylarında çıkar (pilot bunu ölçer). Bu yüzden
  dinleyici metni yalnızca ana konuşmacının dönüşüne DÜŞMEYEN kelimelerden
  kurulur; örtüşmede tüm kelimeler karışıksa "other" denetlenemez ve etiket
  `other_unchecked` işaretlenir (sayısı `audit.md` uyarılarında). Whisper
  sahne notları ("[Gülüşmeler]") konuşma metni sayılmaz.
- **Özellikler** (`featurize.py`; ASLA geleceğe bakmaz): canlıdaki
  `DecisionEngine` -> `modules/features.extract`; karar tiny'si canlıdaki
  `ASR.transcribe_partial`; VAD tüm kayıt boyunca 20 ms akış (nedensel); tiny
  sonucu sanal saatte `at + 150 ms`'de hazır; bağlam yalnızca onset'e kadar
  biten kelimelerden (`[onset-8 sn, onset]` sesi ayrıca yazıya dökülür) ve
  onset'te kırpılmış dönüşlerden. Testle güvence:
  `test_dp_autolabel_features.TestNoLeak` (kesimden sonraki ses, metin ve
  dönüşler değişince özellikler aynı). Doğal veri farkı:
  `ctx_current_is_question` yalnızca söylenen kısımdan (cümlenin tamamı bilinmez).
  Karışık seste tiny her iki konuşmacıyı da duyar; canlıda mikrofon yalnızca
  kullanıcıyı duyar (pilot raporu farkı ölçer).
- **Kestirme denetimi** doğal veride de çalışır (`audit.md`); konum
  özellikleri burada varsayılan AÇIK, sonuç rapora yazılır
  (`--exclude-features position` ile dışarıda). Y5 sonucu denetime bakılmadan
  yorumlanmaz (CLAUDE.md).
- **Bölme** (`split.py`): test >= 300 örnek; backchannel ve interruption >= 100,
  other >= 50; kaynak başına test kümesinin en fazla %20'si; ~%70/15/15 kaynak
  bazında, aynı kaynak iki bölümde yok. Koşul sağlanmazsa eksikler yazılır,
  çıkış kodu 1; **gevşetilmez**. %20 sınırı testte en az 5 kaynak ister; az
  kaynakta test payı %15'i aşar (uyarı). Nihai test kümesi kurulurken
  (`dataset --labels <elle> --split ... --part test`) koşullar ELLE etiketlerle
  yeniden sayılır. Adaylar yeniden üretildiyse (aday numaraları değişir) eski
  bölme, elle etiketler ve bulut yanıtları reddedilir (onset denetimi).
- **Elle etiketleme**: mevcut araç (`tools/label_session.label_loop`); otomatik
  etiket/şüpheli dosyası okunmaz, gösterilmez. Etiket niyete ve bağlama göre;
  karar verilemeyen `x` (belirsiz) değerlendirme dışı; büyük harf = şüpheli.
- **Bulut ikinci kontrol** (`cloud_check.py`): sağlayıcıdan bağımsız `Provider`
  arayüzü; bu depoda gerçek sağlayıcı YOK. Ses ve otomatik etiket gitmez;
  metinden kişi adı, telefon, e-posta, adres çıkarılır (`redact.py`;
  cümle başındaki, listede olmayan ekli olmayan ad kaçabilir: `requests.jsonl`
  göndermeden önce okunmalı). Gönderim `CLOUD_CHECK_ENABLED=1` + `--send` +
  kayıtlı sağlayıcı ister ve etik kurul/kurum veri işleme koşullarına bağlıdır.
- **Paylaşım** (`share.py`): yalnızca `url, start_s, end_s, label`; doğrulayıcı
  ses baytı, fazla sütun ya da yazıya dökülmüş metinden ardışık iki kelime
  bulursa dosyayı siler ve hata verir.
- **Pilot** (`pilot.py`): ayrı kanallı kayıtta temiz kanallar referans; aday
  bulma kesinlik/duyarlılığı, W750 özellik farkı, otomatik etiket uyumu (kappa),
  ölçülen işlem süresinden 20 saat tahmini; elle etiket süresi VARSAYIM (`--label-s`).

### Yapay seslerle uçtan uca deneme

```bash
python tests/e2e/veri_hatti_yapay.py            # ~75 sn; --keep KLASÖR çıktıları saklar
```

Harmonik tonlarla iki "konuşmacı" (gerçek konuşma değil), sahte arka uçlar;
tüm komutlar ayrı süreçte. Bu makinede (20 kaynak x 36 olay) ölçülen:
otomatik etiket yapay doğrulukla 691/691; bölme `ok: false` (yapay veride
söz kesme az: test koşulu için tüm kaynaklar gerekti, eğitim boş kaldı:
eksik olarak yazıldı); kappa 104 ortak örnekte 0,95; pilot kesinlik 1,00,
duyarlılık 0,96; paylaşım doğrulandı. Bu sayılar yalnızca hattın çalıştığını
gösterir, gerçek veride başarım değildir.

## 11. Lisans seçenekleri ve uyum (karar verilmedi)

Depoda henüz `LICENSE` dosyası **yok**; lisans proje ekibinin kararıdır. Aşağıda
seçenekler ve bilinen kısıtlar listelenir; hukuki görüş değildir.

**Bağımlılıklar** (lisans: kurulu paketin meta verisinden, bu makinede okundu;
`*` ile işaretliler kurulu değil, doğrulanmadı):

| paket | sürüm | lisans | not |
|---|---|---|---|
| piper-tts | 1.9.2 | **GPL-3.0-or-later** | `modules/tts.py` içe aktarır: dağıtılan bütün için en kısıtlayıcı |
| faster-whisper | 1.2.1 | MIT | |
| ctranslate2 | 4.9.4 | MIT | |
| silero-vad | 6.3 | MIT | |
| torch | 2.15.0 | BSD-3-Clause ve diğer izin verici | |
| lightgbm | 4.7.0 | MIT | |
| numpy / scipy | 2.5.5 / 1.18.1 | BSD | |
| sounddevice | 0.5.6 | MIT | |
| requests | 2.34.2 | Apache-2.0 | |
| cryptography | 51.0.1 | Apache-2.0 OR BSD-3-Clause | |
| matplotlib | 3.11.2 | PSF tabanlı (matplotlib lisansı) | |
| pyannote.audio* | 4.x | doğrulanmadı (PyPI'de kontrol edin) | yalnızca veri hattı |

**Modeller ve diğer varlıklar** (bu makinede lisans dosyası YOK; hepsi doğrulanmalı):

| varlık | kullanım | durum |
|---|---|---|
| Whisper tiny/small (Systran faster-whisper dönüşümü) | ASR | model kartında kontrol edilmeli |
| tr_TR-dfki-medium (piper sesi, `dataset: dfki`) | TTS | ses ve eğitim verisinin lisansı kontrol edilmeli |
| gemma3:4b (Ollama) | LLM | Gemma kullanım koşulları (OSI lisansı değil); dağıtım ve kullanım kısıtları okunmalı |
| pyannote ayrıştırma hattı (`DATA_DIARIZATION_MODEL`) | veri hattı | Hugging Face'te koşullu erişim; model lisansı sayfasında kontrol edilmeli |
| Archivo yazı tipi | arayüz | SIL OFL 1.1 (`ui/static/fonts/OFL.txt`) |

**Kod için seçenekler**:

| seçenek | ne sağlar | dikkat |
|---|---|---|
| GPL-3.0-or-later | piper-tts ile en açık uyum | türev çalışmalar da GPL olur |
| MIT ya da Apache-2.0 (Apache: patent maddesi) | yeniden kullanım kolay | piper-tts GPL olduğu için birlikte dağıtılan bütün GPL koşullarına girebilir; seçenekler: TTS'i ayrı/isteğe bağlı bileşen yapmak, başka TTS, ya da bu riski hukuki görüşle netleştirmek |
| Karar modülünü ayrı lisanslamak | `modules/decision.py`, `features.py`, `tree_model.py` piper'a bağlı değil | dosya bazında lisans başlıkları ve ayrı paketleme gerekir |

**Veri ve model çıktıları**: paylaşım CSV'si (bağlantı + zaman + etiket) için
CC-BY-4.0 ya da CC0 seçenekleri; ses/metin dağıtılmaz. Herkese açık yayınlardan
eğitilen model ağırlıklarının paylaşımı kaynakların kullanım koşullarına ve
etik kurul kararına bağlıdır. Model açıklama şablonu: `docs/model-karti-sablonu.md`.

## Kontrol listesi (bu README için doğrulanan komutlar/dosyalar)

- Bölüm 10 komutları: `data_pipeline/__main__.py` argparse tanımlarından; tümü `tests/e2e/veri_hatti_yapay.py` ile yapay veride (sahte arka uç) bu makinede çalıştırıldı. `--backend real` yolları ÇALIŞTIRILMADI (model indirme yok). Bölüm 11 paket lisansları `importlib.metadata` ile kurulu paketlerden okundu.

- `python -m venv .venv`, `source .venv/bin/activate`, `.venv\Scripts\activate`, `pip install -r requirements.txt` — standart venv adımları.
- `cp .env.example .env` / `copy .env.example .env` — dosya gerçekten var (`.env.example`).
- `python scripts/download_models.py` — dosya var, sadece piper sesini indirdiği doğrulandı (`scripts/download_models.py` okundu).
- `ollama pull gemma3:4b` — `config.py`'deki `LLM_MODEL` varsayılanıyla (`gemma3:4b`) eşleşiyor.
- `python tests/test_mic.py` — dosya var, çıktı yolu (`test_mic.wav`, repo kökü) kodundan doğrulandı.
- `python modules/tts.py "Merhaba"` — dosyanın docstring'indeki örnekle birebir.
- `python main.py` — dosya var, `modules/controller.py`'yi çağırdığı doğrulandı.
- `python app.py` ve argümanları (`--port`, `--oynat`, `--hiz`, `--tarayici-acma`): `argparse` tanımından. `--oynat 20261225_225220` ve ekranlar bu makinede headless Chrome ile açılıp 1280x720 ve 1920x1080'de yatay taşma ölçüldü (0). Arayüz açık/kapalı gecikme tablosu `tests/unit/ui_latency_bench.py` çıktısından kopyalandı.
- `python modules/controller.py` — dosyanın kendi `if __name__ == "__main__"` bloğu var.
- Ekrandaki `[LISTEN]/[THINKING]/[SPEAK]`, `Sen: `, `Asistan: `, `⚡ KESİLDİ (... ms)`, ısınma satırları ve özet başlıkları — `modules/controller.py` içindeki `self._ui(...)`/`print(...)` çağrılarından birebir alındı.
- `results/sessions/<zaman>.jsonl` olay adları — `modules/controller.py`'deki tüm `self.logger.log(...)` çağrıları tek tek grep'lendi.
- `results/sessions/<zaman>.wav` kanal düzeni (sol=mikrofon, sağ=asistan, 16 kHz) — `SessionRecorder` sınıfının docstring'i ve kodu okundu.
- `results/debug/utt_<n>.wav` — `modules/asr.py`'deki `StreamingASR._save_debug_audio` ve `debug_dir` varsayılanı doğrulandı.
- `python tools/plot_session.py` ve tüm argümanları (`--row-seconds`, `--start`, `--end`, `--out`, `--title`, pozisyonel `session`) — `argparse` tanımları dosyadan birebir okundu.
- `python tools/check_session_sync.py` ve pozisyonel `session` argümanı — `argparse` tanımı dosyadan okundu.
- `tools/replay_session.py`, `tools/label_session.py`, `tools/evaluate.py` komutları ve argümanları — `argparse` tanımlarından; replay örnek komutları bu makinedeki 20261225_171548 ve 20261225_120347 kayıtlarında çalıştırıldı.
- Her `tests/*.py` dosyasının çalıştırma komutu ve çıktı yolu (`results/vad_test.txt`, `results/asr_latency.txt`, `results/llm_comparison.txt`, `results/benchmark_<makine>.txt`, `test_mic.wav`, ya da çıktı yok) — her dosyanın docstring'i ve `RESULTS_PATH`/`OUTPUT_PATH` tanımı tek tek grep'lenip okundu.
- Ayarlar tablosundaki tüm değişken adı ve varsayılan değer — `config.py`'deki `_load()` fonksiyonundan birebir kopyalandı (uydurulan değer yok).
- `requirements.txt` içeriği (`python-dotenv` dahil olmadığı) ve `.gitignore`'daki `*.wav`/`models/`/`.env` kuralları — ilgili dosyalar doğrudan okundu.
- Python sürümü gereksinimi (3.10+) — `config.py`/`modules/audio_io.py`'deki `X | None` tip ipucu sözdiziminin (PEP 604, `from __future__ import annotations` olmadan) minimum sürüm gereksinimi olduğu kontrol edildi; geliştirme ortamı `.venv/bin/python3 --version` ile `3.13.4` olarak doğrulandı.
- TTS örnekleme hızı (22050 Hz) ve `SessionRecorder`'ın hedef hızı (16000 Hz) — `modules/audio_io.py` (`SpeakerOut.DEFAULT_SAMPLE_RATE`) ve `models/tr_TR-dfki-medium.onnx.json`'daki `audio.sample_rate` alanı okunarak doğrulandı.
