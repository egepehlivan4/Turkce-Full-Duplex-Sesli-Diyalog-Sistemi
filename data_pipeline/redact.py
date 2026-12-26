"""Buluta gidecek metinden doğrudan tanımlayıcıları çıkarır (muhafazakâr: fazla
silmek, eksik silmekten iyidir).

  e-posta -> [E-POSTA], telefon -> [TELEFON], adres -> [ADRES], kişi adı -> [AD]
Kişi adı: verilen ad listesi; unvanla birlikte geçen kelime (Ahmet Bey, Dr. Ayşe);
kesme işaretli özel ad (Ahmet'in, Ankara'da); cümle başı DIŞINDA büyük harfle
başlayan kelime; cümle başında yaygın Türkçe adlar (COMMON_NAMES).
Konuşma dökümü biçimleri: sözle söylenen telefon (5+ sayı kelimesi), "ad nokta soyad at gmail
nokta com" biçimli e-posta, küçük harfli yaygın ad ("gül", "deniz" gibi sözcükler de silinir).
Bilinen sınır: cümle başındaki, listede olmayan ve eki olmayan bir ad kaçabilir;
kuru çalıştırma dosyası gönderilmeden önce okunmalıdır.
"""

import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
PHONE = re.compile(r"(?<!\w)(\+?90[\s.-]?)?\(?0?\s?[1-9]\d{2}\)?[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}(?!\w)")
DIGITS = re.compile(r"(?<!\w)\d(?:[\s.-]?\d){6,}(?!\w)")  # 7+ haneli her sayı dizisi
_W = r"[A-Za-zÇĞİÖŞÜçğıöşü0-9.]+"
ADDRESS = re.compile(
    rf"(?:{_W}\s+){{0,3}}(?:Mahallesi|Mah\.|Mh\.|Caddesi|Cad\.|Cd\.|Sokağı|Sokak|Sok\.|Sk\.|Bulvarı|Blv\.)"
    rf"(?:\s+(?:No|Numara|Daire|D|Kat|Blok|Apt\.?|Apartmanı)\s*:?\s*[\w/-]+)*",
    re.IGNORECASE)
ADDRESS_NO = re.compile(r"\b(?:No|Numara|Daire|Kat)\s*:?\s*\d+[\w/-]*", re.IGNORECASE)
TITLES = r"(?:Bey|Hanım|Hanımefendi|Beyefendi|Hoca|Hocam|Usta|Abi|Abla)"
PRE_TITLES = r"(?:Dr\.|Doktor|Prof\.|Profesör|Av\.|Avukat|Sayın|Doç\.)"
COMMON_NAMES = {
    "ahmet", "mehmet", "mustafa", "ali", "hüseyin", "hasan", "ibrahim", "ismail", "osman", "yusuf", "murat", "ömer",
    "ramazan", "halil", "süleyman", "abdullah", "mahmut", "recep", "salih", "fatih", "kadir", "emre", "burak",
    "can", "cem", "ege", "deniz", "kerem", "mert", "onur", "serkan", "volkan", "tolga", "barış", "berk",
    "fatma", "ayşe", "emine", "hatice", "zeynep", "elif", "meryem", "şerife", "zehra", "sultan", "hanife",
    "merve", "özlem", "esra", "büşra", "kübra", "gül", "selin", "ece", "derya", "seda", "ebru", "aslı", "melek",
}
_UPPER = "A-ZÇĞİÖŞÜ"
_NUM = r"(?:sıfır|bir|iki|üç|dört|beş|altı|yedi|sekiz|dokuz|on|yirmi|otuz|kırk|elli|altmış|yetmiş|seksen|doksan|yüz|\d+)"
SPOKEN_PHONE = re.compile(rf"(?<!\w){_NUM}(?:[\s,.-]+{_NUM}){{4,}}(?!\w)", re.IGNORECASE)  # 5+ sayı kelimesi
SPOKEN_EMAIL = re.compile(
    r"(?<!\w)[\w.-]+(?:\s+(?:nokta|alt\s*çizgi|tire)\s+[\w-]+)*\s+(?:at|et|@)\s+[\w-]+"
    r"(?:\s+nokta\s+[\w-]+)+", re.IGNORECASE)


def redact(text: str, names=()) -> str:
    if not text:
        return ""
    s = EMAIL.sub("[E-POSTA]", text)
    s = SPOKEN_EMAIL.sub("[E-POSTA]", s)
    s = PHONE.sub("[TELEFON]", s)
    s = SPOKEN_PHONE.sub("[TELEFON]", s)
    s = DIGITS.sub("[TELEFON]", s)
    s = ADDRESS.sub("[ADRES]", s)
    s = ADDRESS_NO.sub("[ADRES]", s)
    for n in sorted({n.strip() for n in names if n and n.strip()}, key=len, reverse=True):
        s = re.sub(rf"(?<!\w){re.escape(n)}(?:['’]\w+)?(?!\w)", "[AD]", s, flags=re.IGNORECASE)
    s = re.sub(rf"{PRE_TITLES}\s+[{_UPPER}]\w*", "[AD]", s)
    s = re.sub(rf"[{_UPPER}]\w*\s+{TITLES}\b", "[AD]", s)
    s = re.sub(rf"(?<!\w)[{_UPPER}]\w*['’]\w+", "[AD]", s)  # Ahmet'in, Ankara'da

    out, start = [], True
    for tok in re.split(r"(\s+)", s):
        if not tok or tok.isspace():
            out.append(tok)
            continue
        core = re.sub(r"^\W+|\W+$", "", tok)
        is_cap = bool(core) and core[0] in "ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZQWX" and not core.isupper()
        lowered = core.replace("I", "ı").replace("İ", "i").lower()
        # küçük harfle yazılmış yaygın ad da çıkarılır (konuşma dökümü; fazla silmek eksikten iyidir)
        if core and not core.startswith("[") and (lowered in COMMON_NAMES or (is_cap and not start)):
            tok = tok.replace(core, "[AD]")
        out.append(tok)
        start = tok.rstrip().endswith((".", "?", "!", "…", ":"))
    return "".join(out)
