# Türkçe Full-Duplex Sesli Diyalog Sistemi

TÜBİTAK 2209-A başvurusu için prototip. Amaç çalışan bir ürün değil,
ölçülebilir bir deney: asistan konuşurken gelen kullanıcı sesini
"geri bildirim / söz kesme / diğer" diye ayıran karar yöntemlerini
karşılaştırmak.

## Ekip ve platform
- Geliştirici 1: macOS, Apple Silicon (M4)
- Geliştirici 2: Windows
- Kod ZORUNLU olarak çapraz platform olmalı

## Kesin kurallar
- mlx, mlx-whisper, afplay gibi macOS'a özel şeyler KULLANMA
- Mutlak yol yazma; her zaman pathlib.Path kullan
- Platforma/makineye bağlı her ayar config.py içinde, ortam
  değişkeninden okunacak. Kodun geri kalanı platformu bilmeyecek
- Ses çalma: SpeakerOut'un kalıcı sounddevice.OutputStream'i
  (subprocess ile sistem komutu değil)

## Stack
- ASR: faster-whisper, iki kademeli: partial "tiny" (beam 1), final
  "small"; compute_type "int8" (CPU)
- LLM: Ollama HTTP API, http://localhost:11434, model gemma3:4b
- TTS: piper-tts >= 1.4, Türkçe ses tr_TR-dfki-medium
- VAD: silero-vad
- Ses I/O: sounddevice, 16000 Hz, mono, float32
- Eşzamanlılık: thread tabanlı (asyncio YOK)

## Mimari
mikrofon -> VAD -> StreamingASR -> controller -> LLM -> TTS -> hoparlör

- Ana thread (Controller.run): mikrofon okur, VAD ve StreamingASR'ı
  besler, durumu değiştirir. Hiçbir zaman ağır iş yapmaz (final ASR
  dahil).
- StreamingASR kendi thread'inde partial üretir. Konuşma bitince ana
  thread close_utterance() ile sesi alır; final transcribe
  (transcribe_final) response worker'da yapılır.
- Response worker (her tur yeni thread): önceki worker'ı bekler ->
  final ASR -> LLM -> TTS -> SpeakerOut. Aynı anda tek worker
  LLM/TTS/SpeakerOut kullanır; geçmiş konuşma sırasıyla yazılır.
- SpeakerOut: program boyunca açık tek OutputStream; stop() kuyruğu
  boşaltır, ses anında kesilir.
- LLM geçmişinde İŞARET YOK: kesilen cümlenin yalnızca çalınan kısmı (played_ms
  oranı, kelime sınırı) + "…"; kesilme bilgisi yalnızca logda (tts_end, turn_end
  history_text). LLM çıktısındaki parantez içi sahne notları temizlenir; harf
  kalmazsa seslendirilmez (`modules/textproc.py`; 20261226_165210'da LLM
  geçmişteki "[kesildi]"i taklit edip seslendirmişti).

Controller üç durumlu bir FSM:
- LISTEN: asistan sessiz, kullanıcıyı bekliyor
- THINKING: kullanıcı turu bitti; final ASR + LLM sürüyor, henüz ses yok
- SPEAK: TTS çalıyor, mikrofon AÇIK kalıyor

Barge-in kararını strateji verir (modules/strategies.py):
INTERRUPT / WAIT / IGNORE. Kesinti olunca durum hemen LISTEN olur
(ayrı bir INTERRUPTED durumu yok). İptal kontrolü + play() ile
cancel + stop() aynı kilit altında yapılır.

## Araştırma hedefleri
- Yöntemler:
  - Y1 yalnızca VAD (mevcut `vad_only`)
  - Y2 süre eşiği
  - Y3 bağlamsız sınıflandırıcı (`acoustic`)
  - Y4 LLM hakemi (yalnızca çevrimdışı, `modules/llm_judge.py`)
  - Y5 bağlama duyarlı sınıflandırıcı (`context`)
- Y3/Y5 canlıda: `BARGE_IN_MODEL_DIR` (config), `tree_model` + `features`;
  INTERRUPT yalnızca P(interruption) >= modeldeki eşik. Model yoksa/uyuşmuyorsa
  açılışta RuntimeError, başka stratejiye GEÇİLMEZ. Olasılıklar/eşik/süreler
  `strategy_details` olarak loglanır. Replay `--model-dir`; compare `--apply`
  aynı ağaç yolunu kullanır (karar eşitliği testli).
- Karar pencereleri: 300 / 500 / 750 ms, kullanıcı sesinin GERÇEK
  başlangıcından itibaren (log'daki `vad_event.onset_ms`, SPEECH_START
  anı değil).
- Metrikler: yanlış susma oranı, söz kesme yakalama oranı, karar
  gecikmesi.
- Kural: özellikler yalnızca karar anına kadar bilinen bilgiyi kullanır
  (gelecekteki ses/metin/final ASR sızdırılmaz).
- Analizde THINKING'deki kesintiler gerçek barge-in ile karıştırılmaz:
  `interrupt.counted_as` (`"SPEAK"` = barge-in, `"THINKING"` = asistan
  sesi başlamadan iptal, pre_audio dahil). `interrupt.state` kilit
  altındaki durumdur; pre_audio iptali SPEAK durumunda işlenebildiği için
  tek başına yeterli değildir (eski loglarda `counted_as` yoksa `phase`
  `"thinking"` olanlar pre_audio).
- Karar altyapısı: `modules/decision.py` (DecisionEngine, donanımsız,
  zaman ekseni ses akışı; ileride kayıtlı WAV'larda da aynı kod),
  `modules/context.py` (asistan bağlamı, saf fonksiyonlar). Konuşmanın
  fazı durum değişkeninden değil, ONSET anında asistan sesi fiilen
  çalıyor muydu diye belirlenir (iki cümle arası boşluk da SPEAK).
  Asistan sesi başlamadan başlayan konuşma her stratejide hemen iptal.
- Özellikler: `modules/features.py` `extract(snapshot)`; girdi YALNIZCA
  DecisionSnapshot (canlı ve çevrimdışı aynı). Gürültü tabanı
  `snapshot.pre_audio` (onset öncesi en fazla 500 ms). Eksik değer NaN.
  Y3 = ACOUSTIC + ASR, Y5 = Y3 + CONTEXT. `features.py` değişirse
  (kaynak özeti) eski modeller yüklenmez; anlam değişince FEATURE_VERSION artır.
- **Y5 değerlendirmesinden ÖNCE kestirme denetimi ZORUNLU**: `train_classifier`
  her bağlam özelliği için tek başına geri bildirim / söz kesme AUC'u hesaplar
  (meta.json `shortcut_audit`); modelde kullanılan bir özellikte |AUC-0,5| > 0,3
  ("olası kestirme") varsa Y5 sonucu raporlanmaz/yorumlanmaz, önce veri ya da
  özellik düzeltilir. Yönergeli veride konum (`ctx_ms_since_sentence_start`,
  `ctx_spoken_words`) varsayılan dışarıda (`--exclude-features auto`); doğal
  veride kullanılır. `test_counterfactual_position` (geri bildirimde yalnızca
  konum değişince karar değişmez) kalıcıdır. Yönergeli kayıtta tepki yeri dört
  türde dengeli planlanır (`collect_session`, oturum sonu tür x dilim tablosu).
- Bağlam özelliklerinde "söylenen kelime / cümledeki TOPLAM kelime"
  oranı KULLANILMAZ: insan konuşmasında cümlenin toplam uzunluğu karar
  anında bilinmez; TTS metninden alınırsa geleceği sızdırır ve etiketi
  (cümle sonuna yakın araya girme = geri bildirim) ele verir.

## Bilinen sınırlılıklar
- LLM.cancel() / stream_tokens() yarışı: stream_tokens() başta
  `_cancel_event.clear()` çağırır. cancel() bundan hemen önce gelirse
  silinir; LLM ilk cümleyi boşuna üretir (worker cancel_event'i
  kontrol ettiği için bu cümle çalınmaz). Henüz düzeltilmedi.
- Aynı anda tek transcribe (`StreamingASR._transcribe_lock`): final ASR,
  o an süren partial ya da karar tiny'sini BEKLER (worker thread'inde,
  tipik ~100-300 ms gecikme); partial ve karar tiny'si beklemez, kilit
  meşgulse o denemeyi atlar (karar tiny'si için `asr_busy`).
- THINKING'de araya girilen konuşmada final ASR (~1-2 sn) kilidi
  tuttuğu için yeni konuşmanın partial'ları ve karar tiny'leri o süre
  çalışmaz (`asr_busy`); partial'a/ASR'a dayanan yöntemler (Y3-Y5) bu
  durumlarda karar penceresinde metin görmeyebilir.
- Y2 (duration) kısa başlayıp uzayan konuşmayı ("hı hı ... dur bir şey
  soracağım") karar penceresinde kısa gördüğü için TAMAMEN yok sayar;
  karar bir kez verilir, konuşma uzasa da yeniden sorulmaz.
- Pencere W, ses zamanı onset+W-BARGE_IN_DECISION_LEAD_MS'e (30)
  ulaşınca değerlendirilir; snapshot o ana kadar kesilir (`end_ms`),
  loglarda `window_ms` nominal kalır. 300 penceresinin kesimi
  SPEECH_START'tan önceye düştüğü için SPEECH_START anında değerlendirilir;
  onset+300'deki karar tiny'si ona ait değildir (`asr_reason: not_due`).
- Karar gecikmesi (kesimden sonra): `decision_window.timing` (`chunk_wait_ms`:
  kesimden sonra aynı chunk'ta gelen ses, `queue_ms`: chunk gelişinden işlenmesine)
  + `compute_ms`. Y3/Y5 açılışta ısınır (`ClassifierStrategy.warm_up`);
  `tree_model` ağaçları düz dizide, tek satır ~0,05 ms.
- Karar tiny'si 300 ve 520 ms'de (DECISION_ASR_AT_MS), partial ile birlikte
  `temperature=0.0` ve `max_new_tokens` = ASR_PARTIAL_MAX_NEW_TOKENS (16)
  çalışır (`ASR.transcribe_partial`, canlı/ısınma/replay aynı çağrı); final
  (small) whisper varsayılanını korur. Sınır, "hı hı"da token sınırına kadar
  "Hıhıhı..." üretmeyi keser (20261226_165210: ~600 ms -> ~125 ms; normal
  metinler değişmedi). Tekrar normalleştirmesi (`textproc.collapse_repeats`,
  "hıhıhı" -> "hı hı") YALNIZCA `features._asr`'de: onay sözlüğü + ayrı
  `asr_repeat` özelliği (gülme/öksürük de böyle yazılır, tek başına karar
  vermez); ham metin logda/CSV'de kalır. Replay `--asr model` sanal gecikmeyle
  çalışır; ölçülen süre `--asr-latency-ms`'in 1,5 katını aşarsa UYARI.
- Bağlamda `prev_sentence` yalnızca asistanın AYNI turunda tamamlanan
  önceki cümledir; turun ilk cümlesinde None (araya kullanıcı turu
  girdiği için önceki turun sorusu taşınmaz).
- `is_question` (modules/context.py): ünlem kuran "ne" ("Ne yazık ki",
  "Ne güzel", "Ne kadar güzel") ve "ne ... ne" bağlacı soru sayılmaz
  (kelime listesi sınırlı; "Ne kadar sürer" soru kalır).
- `vad_event.audio_ms`/`onset_ms` mikrofonun ilk örneğine göredir;
  oturum WAV'ının başındaki (ısınma süresi kadar) sessizlik dolgusu
  bu sayılara dahil değildir.

## Çevrimdışı tekrar ve değerlendirme
- `tools/replay_session.py`: WAV sol kanalı + JSONL -> gerçek VAD, AYNI
  DecisionEngine ve strateji sınıfları; faz/bağlam `context.assistant_phase_at`
  / `context_at` ile. Karar mantığı araca KOPYALANMAZ (yalnızca
  Controller.run()'ın chunk sıralaması). Sanal saat (ana döngü gecikmesi 0),
  açık döngü; özgün oturumda asistan kesimden önce susturulduysa `truncated`.
- `tools/label_session.py`: kör etiketleme (karar gösterilmez; sağ kanal
  onset'te kısılır). `tools/evaluate.py`: x/n + Wilson, truncated ayrı,
  Cohen kappa.
- `tools/collect_session.py`: yönergeli kayıt (LLM yok, strateji `never`,
  asistan hiç susmaz). Yönergeden sonraki 3 sn içindeki ilk onset bağlanır;
  etiketler `results/labels/<oturum>_yonerge.csv` (labeler `yonerge`).
  Tek konuşmacı + yönerge = doğal veri DEĞİL; yalnızca hat denemesi.
- `tools/train_classifier.py`: Y3/Y5 LightGBM, LOSO, eşik yalnızca eğitim
  verisinin out-of-fold olasılıklarından (>= 3 oturum: oturum bazlı iç CV;
  daha az: sınıf dengeli 5 katlı; örneklem içi eşik YOK) yakalama >= %85; son
  model tüm eğitim verisiyle. torch ve LightGBM AYNI süreçte
  çalışmaz (iki OpenMP; macOS'ta çöker): veri hazırlama (replay, torch) ana
  süreçte, eğitim `--from-dataset` ile alt süreçte; `lightgbm()` torch yüklü
  süreçte hata verir. LightGBM testleri `tests/unit/lgb_cases.py`, torch'suz
  alt süreçte (test_train_classifier başlatır).
- Demo modeli: `train_classifier --demo` (meta `note` + BILGI.md "yalnızca
  demo, başarı ölçüsü değildir"; başarı oranı yazılmaz). Başka oturumda deneme:
  `--dataset-only` + `compare_methods --apply` (eğitim/test oturumu çakışırsa
  hata). Sonuç kötüyse eşik/ayar test verisine göre OYNATILMAZ.
  20261225_120347 + 20261225_171548 (ege, 14 örnek) artık GÖRÜLDÜ: nihai
  test kümesi olarak kullanılmaz. Varsayılan canlı model `demo4` (konum özellikleri yok, `asr_repeat` var,
  max_new_tokens'lı tiny ile; arayüz, deney, canlı aynı).
- `tools/train_and_compare.py`: tüm geçerli yönergeli oturumlar -> eğit ->
  karşılaştır (>= 2 oturum) -> `results/compare/<ad>_ozet.md`; adımlar ayrı
  süreçte, az veri uyarıları özette korunur.
- `modules/llm_judge.py` (Y4): yalnızca çevrimdışı (`compare_methods --y4`,
  W750). temperature 0; geçersiz çıktı/hata ayrı sayılır, oranların n'ine
  girmez. Önbellek results/llm_cache/. dataset.csv'de karar anındaki metinler
  (`ctx_prev_sentence`, `ctx_current_spoken`, `asr_text`).
- `modules/tree_model.py`: LightGBM ağaçları JSON + numpy tahmin (canlı ve
  replay lightgbm import ETMEZ). Dışa aktarma `model_to_string()` metninden
  (dump_model eşik hanesi kaybeder). Sıfır sınırı float32 1e-35f. LightGBM
  ile fark testi lgb_cases.TestTreeModelParity (<= 1e-9; ölçülen 0).
- `tools/compare_methods.py`: Y1/Y2/Y3/Y5 aynı örneklerde; Y2 iki satır
  (öğrenilen: aynı LOSO ayrımıyla; sabit 600 ms). Her tablo tümü ve
  SORUYU CEVAPLA hariç (`no_answer`: eğitimden de çıkarılmış); `no_energy`
  varyantı (train `--drop-features energy`) ayrı bölüm. Başlık "Tek konuşmacı, yönergeli veri: yalnızca hat
  denemesi". Gecikme ses-akışı kesim anı (+ özellik/tahmin), canlı değil.
- Yeni log alanı eklerken eski logların araçları çökertmemesi gerekir
  (alan yoksa varsayılan/tahmin).
- Eski loglarda (`turn_timeline` yok) zaman çizelgesi tahmindir; tekrar
  ile canlı arasında `assistant_finished` gibi on ms'lik yarışlar farklı
  çıkabilir (eşik oynatılarak "düzeltilmez").

## Web arayüzü (`app.py`, `ui/`)
- `python app.py` (canlı) / `python app.py --oynat <oturum>` (yedek sunum: mikrofon,
  Ollama, whisper, torch, model İÇE AKTARILMAZ; testli). Standart kütüphane
  HTTP + SSE, düz HTML/CSS/JS, CDN yok; CSP 'self' (satır içi stil/betik YOK,
  JS `element.style` kullanır).
- Yalnızca 127.0.0.1; Host denetimi; /api/* oturum anahtarı; POST'ta Origin.
- Olaylar `SessionLogger.listener` -> `EventBus` (put_nowait, dolu kuyrukta atılır);
  ses/karar thread'leri beklemez. Karar mantığı arayüze KOPYALANMAZ; olay ->
  çizelge dönüşümü yalnızca `ui/static/app.js` OturumModeli'nde (canlı, kayıt,
  oynatma aynı kod; Node testi gerçek 20261225_225220 loguyla).
- Canlıda bileşenler bir kez yüklenir; her oturum `Controller(components=...,
  strategy=..., listener=...)` ile açılır, `request_stop()` ile biter.
- Karşılaştırma ekranı araç çıktılarını okur, oran/aralık yeniden hesaplamaz.
- Görünüm hedefi `docs/tasarim/tasarim-ornegi.html` (CSS/renkler/canvas oradan);
  Archivo woff2 + OFL `ui/static/fonts/`. Kırmızı (`--yanlis`) YALNIZCA yanlış
  karar ve hata. Dalga gerçek seviyeden: canlıda `ui/levels.py` `LiveLevels`
  (kayıtçıyı kilitsiz okur, `ui_seviye` olayı `keep=False`), kayıtta
  `/api/seviye` (WAV'ın iki kanalı, 20 ms RMS dB). Sahte seviye üretilmez.
- Uyarı biçimi `{tur, ne, yap, ayrinti, oncelik, dugme}`; en küçük `oncelik`
  görünür, diğerleri açılır. Deney (katılımcı) ekranı yok.

## Deney modu ve gizlilik (`app.py --deney`, `ui/experiment.py`, `ui/static/deney.js`)
- Akış onam -> ses_kontrolu -> alistirma (Y2, analiz dışı) -> A -> mola -> B -> bitis;
  Y1/Y5 sırası dengeli (AB/BA). Durum `results/deney/<kod>/durum.json` (şifresiz;
  yalnızca kod/adım/sıra/zaman/etik). Deneme `tamam` | `eksik`; adım `yarim` ise
  yeniden yap ya da eksik bırak. Katılımcı (K..) modu ETHICS_APPROVAL boşken açılmaz.
- Deney açıkken diğer API'ler 423, sekmeler gizli; katılımcıya yöntem/dalga/karar
  GİTMEZ (`experiment_status` yontem=None).
- Deneyi kapatmak (diğer ekranları açmak) kasa parolası ister; deneyde StreamingASR
  `save_debug=False` (şifresiz results/debug WAV'ı yazılmaz). CV grubu katılımcı kodu
  (`train_classifier.cv_group`).
- `modules/secure_store.py`: scrypt + AES-256-GCM, kayıt kayıt ekleme (yarım kuyruk
  tolere), anahtar yalnızca bellekte; parola SDS_PAROLA ya da sorulur, `.env`'de ise
  reddedilir. Araçlar `.enc`'i şeffaf açar (`replay_session.load_events/load_wav`).
  Katılımcı metinleri şifresiz CSV'ye yazılmaz (replay CSV, dataset.csv).
- `tools/delete_participant.py` (liste + kodu yeniden yazma onayı), `tools/final_analysis.py`
  (H1 McNemar çevrimdışı oof 750 ms; H2 Wilcoxon canlı katılımcı; küme bootstrap seed 0;
  yetersiz veri sınırları; hata dökümü katılımcı verisinde şifreli; yapay veri işaretli).
- Etiketlemede büyük harf B/S/D = şüpheli; train_classifier `--suspicious-weight`.
- Doğrulama: `tests/e2e/yapay_deney.py` (yapay katılımcılar, gerçek sunucu),
  `tests/browser/deney_tikla.js` (headless Chrome gerçek tıklama).
- Bilinen: `kill -9` ilk ses ara kaydından önce gelirse WAV yoktur (log vardır);
  deneme `eksik` işaretlenir.

## Doğal veri hattı (`data_pipeline/`, İP1)
- Ayrı bağımlılık `data_pipeline/requirements-data.txt` (pyannote.audio 4.x, torch<2.16);
  canlı `requirements.txt`'e dokunulmaz. `data/` git dışı (istisna `data/sources.csv`, `data/prompts/`).
- İndirici YOK; `sources.csv` izin durumu boş/ret ise kaynak işlenmez.
- Adımlar ayrı komut (`python -m data_pipeline <adım>`), kaynak başına atomik çıktı + girdi
  parmak izi (devam). Gerçek model/ağ arka uçları arayüz arkasında, `--backend fake` sahte;
  testler model indirmez, API çağırmaz. Ayrıştırma exclusive OLMAYAN çıktı.
- Etiket geleceğe bakabilir, ÖZELLİKLER ASLA: DecisionEngine + features.extract + tiny
  `transcribe_partial` aynen; `TestNoLeak` kalıcı. `other` = metin boş VE no_speech_prob yüksek.
- Doğal veride kestirme denetimi `audit.md`'ye yazılır (konum özellikleri açık).
- Bölme koşulları gevşetilmez (eksik yazılır); paylaşım yalnızca url + zaman + etiket
  (doğrulayıcı sızıntıda dosyayı siler). Bulut kontrol varsayılan kapalı + kuru çalıştırma;
  gerçek sağlayıcı yok; ses ve otomatik etiket gitmez, kişisel bilgiler çıkarılır.
- İzin: yalnızca yazili_izin/acik_lisans/etik_kurul_onayi/yapay_veri (izin listesi). Dinleyici
  metni ana konuşmacının dönüşüne düşmeyen kelimeler; örtüşmede ayrılamıyorsa `other_unchecked`.
  Devam parmak izi ayarları ve kodu (code_hash) içerir. Etiket/bölme/bulut yanıtı onset ile
  güncel adaylara bağlanır (eskiyse ret).
- LICENSE seçilmedi (README §11: seçenekler ve uyum; piper-tts GPL-3.0-or-later).

## Testler
- Donanımsız unit testler: `python -m unittest discover -s tests/unit -v`
  (standart unittest; mikrofon/hoparlör/whisper/Ollama/piper sahte,
  loglar geçici klasöre yazılır).
- Bağımlılık: lightgbm (onaylı; yalnızca sınıflandırıcı araçları). sklearn YOK.

## Çalışma tarzı
- Türkçe açıkla
- Küçük adımlarla ilerle; bir seferde bir dosya
- Her modül tek başına çalıştırılabilir olsun (if __name__ == "__main__")
- Yeni bağımlılık eklemeden önce sor
- Kodu yazdıktan sonra NE YAPTIĞINI kısaca anlat
