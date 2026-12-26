# Model kartı: <model adı> (şablon)

> Her yayımlanan model (ör. `results/models/<ad>/`) için doldurun. Sayılar yalnızca
> araç çıktısından kopyalanır; ölçülmeyen alan "ölçülmedi" yazılır.

## Özet
- Ad / sürüm / tarih:
- Görev: asistan konuşurken gelen kullanıcı sesini backchannel / interruption / other ayırmak
- Yöntem: Y3 (akustik + ASR) | Y5 (+ bağlam); pencereler 300 / 500 / 750 ms
- Özellik sürümü (`FEATURE_VERSION`) ve `features.py` özeti (`meta.json`):
- Dışarıda bırakılan özellik grupları (`excluded_groups`):

## Eğitim verisi
- Kaynaklar (sayı, tür, toplam saat), `sources.csv` sürümü:
- Etiket kaynağı: otomatik (zayıf) / elle; şüpheli ağırlığı:
- Sınıf dağılımı (pencere başına):
- Yönergeli mi doğal mı; tek konuşmacı mı:
- Kestirme denetimi sonucu (`audit.md` / `shortcut_audit`):

## Değerlendirme
- Test kümesi: bölme adı, örnek sayısı, sınıf sayıları, kaynak sayısı (en fazla %20 kuralı)
- Etiketleyici uyumu: n, Cohen kappa
- Yanlış susma / söz kesme yakalama (x/n, Wilson aralığı), makro F1, PR-AUC, karar gecikmesi:
- Eşik kaynağı (`threshold_source`); test verisine göre ayar YAPILMADI beyanı:

## Kullanım ve sınırlar
- Amaçlanan kullanım: araştırma prototipi; tıbbi/acil kullanım için değil
- Bilinen sınırlılıklar (tek konuşmacı, yönergeli veri, karışık kanal farkı, ASR hataları):
- Desteklenmeyen durumlar:

## Lisans ve etik
- Kod lisansı / model ağırlıklarının lisansı (bkz. README §11):
- Eğitim verisinin kullanım koşulları; ses/metin dağıtılmadı (yalnızca bağlantı + zaman + etiket)
- Etik kurul kararı (kurul, tarih, no):
- Kişisel veri: buluta ne gitti (kuru çalıştırma dosyası), ne gitmedi
