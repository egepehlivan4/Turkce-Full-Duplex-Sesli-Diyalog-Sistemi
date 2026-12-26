"""Katılımcı verisinin diskte şifrelenmesi (deney modu).

Anahtar HİÇBİR YERE yazılmaz: araştırmacının parolasından scrypt ile türetilir
ve yalnızca bellekte durur. Deney klasöründeki `kasa.json` yalnızca tuz,
scrypt ayarları ve parolanın doğru olup olmadığını anlamaya yarayan şifreli
bir sınama değeri içerir (anahtar değildir; ondan anahtar çıkarılamaz).

PAROLA UNUTULURSA KAYITLAR AÇILAMAZ. Kurtarma yolu yoktur; parolayı kayıtlardan
ayrı, güvenli bir yerde (ör. kâğıtta, kilitli dolapta) saklayın.

Dosya biçimi (eklemeli, yarıda kesilmeye dayanıklı):
    MAGIC (8) + dosya_kimliği (16) + kayıtlar
    kayıt = uzunluk (4, big-endian) + nonce (12) + AES-256-GCM şifreli metin
    AAD   = dosya_kimliği + kayıt sırası (8)  -> kayıtların yeri değişemez
Son kayıt yarım kalmışsa (Ctrl+C, elektrik) okuma ondan önce durur ve
`truncated` döner; önceki kayıtlar sağlamdır. Değiştirilmiş kayıt hata verir.

Araçlar parolayı SDS_PAROLA ortam değişkeninden ya da sorarak (getpass) alır.
Parola .env dosyasına (repo klasöründe) YAZILMAMALI; yazılmışsa reddedilir.
"""

import base64
import getpass
import json
import os
import secrets
import struct
import threading
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

MAGIC = b"SDSENC1\n"
VAULT_FILE = "kasa.json"
ENC_SUFFIX = ".enc"
CHECK_PLAIN = b"SDS-KASA-DOGRULAMA"
MIN_PASSWORD_LEN = 12
SCRYPT = {"n": 2**17, "r": 8, "p": 1}  # OWASP önerisi; eski kasalar kendi parametresiyle açılır
CHUNK = 1 << 20  # büyük dosyalar (WAV) 1 MiB'lık kayıtlara bölünür
PASSWORD_ENV = "SDS_PAROLA"
FORGET_WARNING = "PAROLA UNUTULURSA KAYITLAR AÇILAMAZ: kurtarma yolu yoktur."


class WrongPassword(Exception):
    pass


class CorruptFile(Exception):
    pass


def _derive(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return Scrypt(salt=salt, length=32, n=n, r=r, p=p).derive(password.encode("utf-8"))


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


class SealedWriter:
    """Eklemeli şifreli dosya. write() her çağrıyı bir kayıt olarak yazar ve
    işletim sistemine aktarır (flush): süreç çökerse yazılanlar kalır."""

    def __init__(self, path: Path, key: bytes):
        self.path = Path(path)
        self._aead = AESGCM(key)
        self._lock = threading.Lock()
        if self.path.exists() and self.path.stat().st_size > 0:
            # yarıda kalmış dosyaya devam: kimliği ve kayıt sayısını oku, yarım kaydı kes
            records, truncated, file_id, good_end = _scan(self.path, key)
            self._file_id, self._index = file_id, len(records)
            self._f = open(self.path, "r+b")
            self._f.truncate(good_end)
            self._f.seek(good_end)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file_id, self._index = secrets.token_bytes(16), 0
            self._f = open(self.path, "wb")
            self._f.write(MAGIC + self._file_id)
            self._f.flush()

    def write(self, data) -> int:
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        nonce = secrets.token_bytes(12)
        with self._lock:
            ct = self._aead.encrypt(nonce, raw, self._file_id + struct.pack(">Q", self._index))
            self._f.write(struct.pack(">I", len(nonce) + len(ct)) + nonce + ct)
            self._f.flush()
            self._index += 1
        return len(data)

    def flush(self) -> None:
        with self._lock:
            self._f.flush()

    def close(self) -> None:
        with self._lock:
            if self._f.closed:
                return
            self._f.flush()
            os.fsync(self._f.fileno())
            self._f.close()


def _scan(path: Path, key: bytes) -> tuple:
    """(kayıtlar, yarım_kaldı_mı, dosya_kimliği, sağlam_son_bayt)."""
    aead = AESGCM(key)
    data = Path(path).read_bytes()
    if not data.startswith(MAGIC) or len(data) < len(MAGIC) + 16:
        raise CorruptFile(f"şifreli dosya değil: {path}")
    file_id = data[len(MAGIC):len(MAGIC) + 16]
    pos, out = len(MAGIC) + 16, []
    while pos < len(data):
        if pos + 4 > len(data):
            return out, True, file_id, pos
        (n,) = struct.unpack(">I", data[pos:pos + 4])
        if pos + 4 + n > len(data):
            return out, True, file_id, pos
        body = data[pos + 4:pos + 4 + n]
        # elektrik kesintisi: fsync'siz kuyruk sıfırla dolu ya da son kayıt çöp olabilir
        last = pos + 4 + n == len(data) or not data[pos:].strip(b"\x00")
        try:
            if n < 12 + 16:
                raise ValueError("kısa kayıt")
            out.append(aead.decrypt(body[:12], body[12:], file_id + struct.pack(">Q", len(out))))
        except (InvalidTag, ValueError):
            if last:  # elektrik kesintisi: fsync'siz kuyruk sıfır/çöp olabilir -> yarım kuyruk
                return out, True, file_id, pos
            raise CorruptFile(f"{path}: kayıt {len(out)} açılamadı (yanlış anahtar ya da değiştirilmiş)") from None
        pos += 4 + n
    return out, False, file_id, pos


class Vault:
    """Bir deney klasörünün anahtarı (yalnızca bellekte)."""

    def __init__(self, root: Path, key: bytes):
        self.root = Path(root)
        self._key = key

    # --- oluşturma / açma ------------------------------------------------------

    @staticmethod
    def exists(root: Path) -> bool:
        return (Path(root) / VAULT_FILE).is_file()

    @classmethod
    def create(cls, root: Path, password: str) -> "Vault":
        root = Path(root)
        if cls.exists(root):
            raise FileExistsError(f"kasa zaten var: {root / VAULT_FILE}")
        if len(password) < MIN_PASSWORD_LEN:
            raise ValueError(f"parola en az {MIN_PASSWORD_LEN} karakter olmalı")
        salt = secrets.token_bytes(16)
        key = _derive(password, salt, **SCRYPT)
        nonce = secrets.token_bytes(12)
        check = nonce + AESGCM(key).encrypt(nonce, CHECK_PLAIN, b"kasa")
        root.mkdir(parents=True, exist_ok=True)
        meta = {"surum": 1, "kdf": "scrypt", **SCRYPT, "tuz": _b64(salt), "sinama": _b64(check),
                "uyari": FORGET_WARNING}
        tmp = root / (VAULT_FILE + ".tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, root / VAULT_FILE)
        return cls(root, key)

    @classmethod
    def open(cls, root: Path, password: str) -> "Vault":
        root = Path(root)
        meta = json.loads((root / VAULT_FILE).read_text(encoding="utf-8"))
        key = _derive(password, base64.b64decode(meta["tuz"]), meta["n"], meta["r"], meta["p"])
        check = base64.b64decode(meta["sinama"])
        try:
            if AESGCM(key).decrypt(check[:12], check[12:], b"kasa") != CHECK_PLAIN:
                raise WrongPassword("parola yanlış")
        except InvalidTag:
            raise WrongPassword("parola yanlış") from None
        return cls(root, key)

    # --- dosyalar --------------------------------------------------------------

    def writer(self, path: Path) -> SealedWriter:
        return SealedWriter(path, self._key)

    def read_records(self, path: Path) -> tuple:
        """(kayıtlar, yarım_kaldı_mı)."""
        records, truncated, _, _ = _scan(path, self._key)
        return records, truncated

    def read_bytes(self, path: Path) -> tuple:
        records, truncated = self.read_records(path)
        return b"".join(records), truncated

    def write_bytes_atomic(self, path: Path, data: bytes) -> None:
        """Tamamını yaz (ör. WAV): önce geçici dosya, sonra yer değiştir; yarıda
        kesilirse eski dosya sağlam kalır."""
        path = Path(path)
        tmp = path.with_name(f"{path.name}.{secrets.token_hex(4)}.tmp")
        w = SealedWriter(tmp, self._key)
        try:
            for i in range(0, max(len(data), 1), CHUNK):
                w.write(data[i:i + CHUNK])
        finally:
            w.close()
        os.replace(tmp, path)

    def read_jsonl(self, path: Path) -> tuple:
        """(olaylar, bozuk satır sayısı, yarım_kaldı_mı)."""
        records, truncated = self.read_records(path)
        events, bad = [], 0
        for rec in records:
            for line in rec.decode("utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1
        return events, bad, truncated


class SessionStore:
    """Controller için: oturum logu ve WAV'ı bu klasöre YALNIZCA şifreli yazar."""

    def __init__(self, vault: Vault, directory: Path):
        self.vault = vault
        self.dir = Path(directory)
        self._wav_lock = threading.Lock()

    def log_path(self, session_id: str) -> Path:
        return self.dir / f"{session_id}.jsonl{ENC_SUFFIX}"

    def wav_path(self, session_id: str) -> Path:
        return self.dir / f"{session_id}.wav{ENC_SUFFIX}"

    def open_log(self, path: Path) -> SealedWriter:
        return self.vault.writer(path)

    def save_wav(self, recorder, session_id: str) -> Path:
        """Kaydın o ana kadarki hâli (ara kayıt da aynı yolu kullanır; atomik)."""
        path = self.wav_path(session_id)
        with self._wav_lock:  # anlık görüntü de kilit içinde: eski (kısa) görüntü sonrakini ezmesin
            data = recorder.wav_bytes()
            self.vault.write_bytes_atomic(path, data)
        return path


# --- araçlar için: kasayı bul, parolayı al -----------------------------------------

_OPEN: dict = {}


def find_root(path: Path) -> Path | None:
    """Dosyanın üstündeki klasörlerde kasa.json arar."""
    for parent in [Path(path).resolve(), *Path(path).resolve().parents]:
        if (parent / VAULT_FILE).is_file():
            return parent
    return None


def is_encrypted(path: Path) -> bool:
    return str(path).endswith(ENC_SUFFIX)


def check_env_file(base_dir: Path) -> None:
    """Parola repo klasöründeki .env'de durmamalı (anahtar repoda olmasın)."""
    env = Path(base_dir) / ".env"
    if env.is_file() and PASSWORD_ENV in env.read_text(encoding="utf-8", errors="ignore"):
        raise RuntimeError(f"{PASSWORD_ENV} .env dosyasında: parolayı oradan silin (repo klasöründe anahtar durmaz). "
                           f"Ortam değişkeni olarak yalnızca o terminal için verin ya da sorulunca yazın.")


def unlock(root: Path, ask=getpass.getpass) -> Vault:
    """Kasa açık değilse parolayı SDS_PAROLA'dan ya da sorarak alır (süreç içinde önbellekli)."""
    from config import BASE_DIR

    root = Path(root).resolve()
    if root in _OPEN:
        return _OPEN[root]
    check_env_file(BASE_DIR)
    password = os.environ.get(PASSWORD_ENV) or ask(f"Deney kasası parolası ({root}): ")
    vault = Vault.open(root, password)
    _OPEN[root] = vault
    return vault


def vault_for(path: Path) -> Vault:
    root = find_root(path)
    if root is None:  # ör. results/analysis/<model>/hata_dokumu.csv.enc: kasa deney klasöründe
        from config import SETTINGS

        root = Path(SETTINGS.experiment_dir) if Vault.exists(SETTINGS.experiment_dir) else None
    if root is None:
        raise FileNotFoundError(f"{path}: üst klasörlerde {VAULT_FILE} yok (şifreli dosyanın kasası bulunamadı)")
    return unlock(root)


if __name__ == "__main__":
    import sys

    # Şifreli bir dosyayı ekrana yazar (ör. analiz çıktısı hata_dokumu.csv.enc).
    if len(sys.argv) != 2:
        print("kullanım: python -m modules.secure_store <dosya.enc>")
        sys.exit(2)
    data, cut = vault_for(Path(sys.argv[1])).read_bytes(Path(sys.argv[1]))
    sys.stdout.write(data.decode("utf-8", errors="replace"))
    if cut:
        print("\n[uyarı: dosyanın sonu yarım kalmış]", file=sys.stderr)
