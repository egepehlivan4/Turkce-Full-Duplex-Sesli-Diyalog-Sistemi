"""Doğal Türkçe konuşmadan eğitim/test verisi hattı (İP1).

Adımlar ayrı komutlardır (python -m data_pipeline <adım>); her adım kaynak
başına çıktısını atomik yazar, yarıda kalırsa aynı komut kaldığı yerden devam
eder. Model/ağ gerektiren arka uçlar (pyannote, faster-whisper, bulut dil
modeli) arayüz arkasındadır ve sahte sürümleri vardır; testler ve yapay uçtan
uca deneme gerçek model indirmez, ağa çıkmaz.
"""
