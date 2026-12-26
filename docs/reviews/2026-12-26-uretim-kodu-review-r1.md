# Veri hattı + BHR 1. tur raporu (2026-12-26)

Dal: `feature/veri-hatti` (feature/deney-analiz üzerinden), push edildi, main'e merge YOK.
Son commit: fc42609. Codex çalıştırılmadı (onaylı atlama).

## Testler (bu oturumda ölçüldü)
- Birim: 317 test x 3 tur OK; lgb_cases 9 test x 3 tur OK (son düzeltmelerden SONRA).
- Yapay uçtan uca veri hattı (`tests/e2e/veri_hatti_yapay.py`, 20 kaynak x 36 olay): otomatik etiket
  yapay doğrulukla 691/691; kappa 104 ortak örnekte 0,9465; pilot kesinlik 1,00, duyarlılık 0,96;
  bölme `ok: false` (yapay veride söz kesme az: eğitim bölümü boş kaldı, eksik olarak yazıldı).
- Yapay deney (`tests/e2e/yapay_deney.py`, 2 kişi): çalıştı, "YAPAY VERİ" işaretli.
- ÇALIŞTIRILMADI: `tests/browser/deney_tikla.js` (headless Chrome; parola alanı için güncellendi ama
  bu turda koşulmadı), Windows, `--backend real` yolları (pyannote/whisper indirme yok).

## BHR 1. tur (tek tur; yeni tur başlatılmadı)
Üç bağımsız inceleyici, üç dalın üretim kodu. Üçü de REVISE.

| dal | CRITICAL | MAJOR | MINOR/NIT | düzeltilen |
|---|---|---|---|---|
| arayuz | 0 | 3 | 9 + 1 NIT | 3 MAJOR |
| deney-analiz | 1 | 6 | 7 + 1 NIT | 1 CRITICAL + 6 MAJOR |
| veri-hatti | 0 | 9 | 6 | 9 MAJOR (+1 MINOR: BOM) |

Düzeltilenler (hepsi testli; 3c548ee, fc42609):
- deney: deney modunda şifresiz `results/debug/utt_<n>.wav` yazılıyordu (CRITICAL) -> `save_debug=False`;
  katılımcı ekranından "Deneyi kapat" ile tüm çözülmüş metinler + yöntem açılabiliyordu -> kasa parolası;
  sıfırla dolu/çöp son kayıt dosyayı okunmaz yapıyordu -> yarım kuyruk; yapay veri işareti yanlış
  anahtarı okuyordu (`etik` / `etik_onay`); `hata_dokumu.csv.enc` belgelenen komutla açılmıyordu;
  katılımcı silme şifreli CSV'yi bırakıyordu; CV aynı katılımcının oturumlarını ayrı katmana koyuyordu.
- arayuz: çerçeveye alıp tıklatma (frame-ancestors yok); paylaşılan mikrofonun taşma sayacı sonraki
  oturumlara yanlış taşma yazdırıyordu; aynı saniyede iki oturum aynı log/WAV'a yazabiliyordu.
- veri-hatti: örtüşmede ana konuşmacının sözleri dinleyici metni sayılıyordu; "[Gülüşmeler]" metin
  sayılıyordu; kişisel bilgi temizliği Konuşan/Dinleyici etiketlerini bozuyordu ve sözle söylenen
  telefon/e-posta, küçük harfli adı kaçırıyordu; izin kapısı "izin yok", "-" gibi değerleri kabul
  ediyordu; devam parmak izi ayar/kod değişikliğini görmüyordu; elle etiket/bölme/bulut yanıtı yeniden
  numaralanan adaylara sessizce bağlanıyordu; nihai test kümesi elle etiketlerle denetlenmiyordu;
  paylaşım denetimi bölüm adı içeren URL'leri reddediyordu.

İnceleyicinin önerisinden SAPAN iki karar:
- Örtüşmede metin ayrılamıyorsa öneri "unclear" idi. Bu, örtüşmedeki TÜM geri bildirimleri atardı; onun
  yerine etiket dönüş dinamiğinden kalır, `other_unchecked` işaretlenir ve sayısı audit.md'ye yazılır
  (yapay veride 350 etiket).
- Şifreli dosyada SON kaydın değiştirilmesi artık "bozuk" değil "yarım" bildirilir (elektrik
  kesintisinden ayırt edilemez; kesip atmakla aynı güç). Ortadaki değişiklik hâlâ CorruptFile.

Kalan (düzeltilmedi, MINOR/NIT):
- arayuz: Content-Length doğrulaması; sunucu yeniden başlayınca SSE eski anahtarla kalıcı kapanıyor;
  kulaklık uyarısı yeniden başlatma gerektirdiğini söylemiyor; paylaşılan ASR durumu oturumlar arası
  temizlenmiyor; karşılaştırma ekranı "other"da susmayı yanlış susma sayıyor (veride henüz other yok)
  ve 600 ms'yi sabit yazıyor; karşılaştırma listesi ada göre sıralı; seviye hatası gizleniyor;
  retry yarışı; LiveLevels.stop zaman aşımında ikinci tick; HEAD /api/olaylar.
- deney: WAV ara kaydı ile son kayıt yarışı; Wilcoxon sıfır farkları n'den düşmüyor; AB/BA dengesi
  çekilenleri de sayıyor; "Erken bitir" kısa denemeyi tamam sayıyor; giriş ekranı kayıtlı kodları
  gösteriyor; yarım şifreli log analizde uyarısız; scrypt n=2^15; `_first_word` Türkçe küçük harf değil.
- veri-hatti: TestNoLeak pencere başına değil (yalnızca en büyük pencere); duraksama adayı ana
  konuşmacının sürdürmesine göre seçiliyor (seçim etkisi); VAD listesi aday başına baştan taranıyor;
  pyannote'a dosya yolu yerine dalga verilebilir (Windows/FFmpeg); etiketleyiciye hangi sesin dinleyici
  olduğu söylenmiyor.
- Bu düzeltmelerden önce yazılmış `results/debug/*.wav` dosyaları silinmedi (deney henüz yapılmadı).

## Öneri iş paketleri: durum

| İP | kod | ölçüt (öneri) | bugünkü durum |
|---|---|---|---|
| İP1 Veri kümesi | hazır: kaynak listesi + izin kapısı, 16 kHz, ayrıştırma (pyannote 4.x, exclusive değil), adaylar, metin, otomatik etiket, özellik, kestirme denetimi, bölme, kör etiketleme, kappa, bulut kontrol (kuru), pilot, paylaşım | >= 20 saat işlenmiş; >= 300 doğrulanmış test; kappa | 0 saat gerçek veri; 0 doğrulanmış örnek; yalnızca yapay seslerle denendi |
| İP2 Model | özellikler, Y1-Y5, LightGBM LOSO, canlı ağaç modeli | Y3/Y5 üç pencerede; Y5 gecikme <= 750 ms | yalnızca tek konuşmacı yönergeli veride demo modeli (demo4, başarı ölçüsü değil); doğal veride eğitilmedi |
| İP3 Canlı test | canlı sistem, web arayüzü, deney modu (onam, AB/BA, şifreli kayıt) | gerçek zamanlı; >= 10 katılımcı Y1+Y5 | 0 katılımcı; ETHICS_APPROVAL boş (katılımcı modu açılmaz) |
| İP4 Analiz | final_analysis (H1 McNemar, H2 Wilcoxon, hata dökümü) | Y5 yanlış susma Y1'e göre >= %50 düşük; yakalama >= %85 | yalnızca yapay veride çalıştı; sonuç yok |

## Hâlâ insan / veri bekleyen işler
- Etik kurul onayı (katılımcı modu ve doğal verinin kullanımı buna bağlı).
- >= 10 gerçek kaynak seçimi, her biri için yazılı izin / açık lisans kaydı (`data/sources.csv`), yerel ses.
- Hugging Face'te pyannote model koşullarının kabulü + `HF_TOKEN`; `requirements-data.txt` kurulumu
  (pyannote 4.x + torch<2.16 birlikte çözülüyor mu denenmedi).
- >= 20 saat sesin gerçek arka uçlarla işlenmesi; pilot (ayrı kanallı kayıt bulunursa).
- Elle etiketleme: >= 300 test örneği; >= 100 örnekte ikinci etiketleyici.
- Bulut sağlayıcısı seçimi ve veri işleme koşulları (bu depoda gerçek sağlayıcı yok).
- >= 10 katılımcıyla Y1/Y5 deney oturumları.
- LICENSE seçimi (README §11; piper-tts GPL-3.0-or-later); model lisanslarının (Whisper, piper sesi,
  gemma3, pyannote) kontrolü.
- Windows'ta deneme (Geliştirici 2).
