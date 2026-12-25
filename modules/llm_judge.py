"""
Y4 -- dil modeli hakemi (YALNIZCA çevrimdışı karşılaştırma; canlıda yok).

Girdi: asistanın önceki cümlesi + o ana kadar söylediği + kullanıcının 750 ms
penceresindeki tiny metni (karar anına kadar bilinen bilgi). Çıktı yalnızca
backchannel / interruption / other.

Mevcut Ollama ayarları (LLM_BASE_URL, LLM_MODEL = gemma3:4b, LLM_TIMEOUT_S);
temperature 0, kısa çıktı (num_predict 8). Sonuç durumları ayrı sayılır,
sessizce bir sınıfa atanmaz:
  ok       - çıktı tam olarak üç etiketten biri (baştaki/sondaki noktalama hariç)
  invalid  - model başka bir şey yazdı (ham çıktı saklanır)
  error    - bağlantı/HTTP/zaman aşımı (önbelleğe ALINMAZ, sonra yeniden denenir)

Yanıt süresi gerçek HTTP süresidir (ilk ölçümden önce bir ısınma isteği).
Önbellek (results/llm_cache/llm_judge.jsonl) istem + model + seçenek
özetine göre; önbellekten gelen sonuç İLK ölçülen süreyi taşır (cached=True).

Tek başına:
    python modules/llm_judge.py "Kaydınız var mı?" "Kaydınız varsa" "evet var"
"""

import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SETTINGS

LABELS = ("backchannel", "interruption", "other")
CACHE_PATH = SETTINGS.base_dir / "results" / "llm_cache" / "llm_judge.jsonl"
NUM_PREDICT = 8
PROMPT_VERSION = "1"

SYSTEM_PROMPT = (
    "Bir sesli asistan konuşurken kullanıcı ses çıkardı. Görevin bu sesin türünü belirlemek.\n"
    "- backchannel: kullanıcı yalnızca dinlediğini gösteriyor (hı hı, evet, tamam, anladım); asistan devam etmeli.\n"
    "- interruption: kullanıcı sözü almak istiyor (soru, itiraz, durdurma, soruya cevap); asistan susmalı.\n"
    "- other: konuşma değil ya da asistana yönelik değil (öksürük, gülme, gürültü, başka biriyle konuşma).\n"
    "Yalnızca tek kelime yaz: backchannel, interruption ya da other."
)


def build_prompt(prev_sentence: str | None, current_spoken: str | None, asr_text: str | None) -> str:
    prev = f'"{prev_sentence}"' if prev_sentence else "(yok; asistan yeni bir konuşmaya başladı)"
    current = f'"{current_spoken}"' if current_spoken else "(henüz bir şey söylemedi)"
    if asr_text and asr_text.strip():
        user = f'Kullanıcının sesinin ilk 750 ms\'si (otomatik yazıya dökme, hatalı olabilir): "{asr_text.strip()}"'
    else:
        user = "Kullanıcının sesinden METİN ÇIKARILAMADI (otomatik yazıya dökme boş ya da yok); yalnızca ses vardı."
    return (
        f"Asistanın önceki cümlesi: {prev}\n"
        f"Asistanın şu anki cümlesinde o ana kadar söylediği: {current}\n"
        f"{user}\n"
        "Cevap (backchannel / interruption / other):"
    )


def parse_label(raw: str) -> str | None:
    """Tam olarak bir etiket (büyük/küçük harf, baş/son boşluk ve noktalama
    serbest); başka her şey None."""
    text = (raw or "").strip().strip(".,;:!?\"'`*()[] \n\t").lower()
    return text if text in LABELS else None


@dataclass(frozen=True)
class Judgement:
    status: str  # ok | invalid | error
    label: str | None
    raw: str
    response_ms: float | None
    cached: bool = False
    error: str | None = None


class LLMJudge:
    def __init__(self, cache_path: Path | None = CACHE_PATH, llm=None, model: str | None = None):
        if llm is None:
            from modules.llm import LLM

            llm = LLM(model=model, system_prompt=SYSTEM_PROMPT, temperature=0.0)
        self.llm = llm
        self.model = llm.model
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self._cache = self._load_cache()
        self._warm = False
        self.warmup_ms = None

    def _load_cache(self) -> dict:
        out = {}
        if self.cache_path is not None and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    out[rec["key"]] = rec
        return out

    def _key(self, prompt: str) -> str:
        blob = json.dumps([PROMPT_VERSION, self.model, SYSTEM_PROMPT, prompt, NUM_PREDICT], ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _payload(self, prompt: str) -> dict:
        return {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": NUM_PREDICT},
        }

    def _warmup(self) -> None:
        if not self._warm:
            self._warm = True
            self.warmup_ms = self.llm.warmup() * 1000.0  # model yükleme süresi ölçümlere karışmasın

    def judge(self, prev_sentence, current_spoken, asr_text) -> Judgement:
        prompt = build_prompt(prev_sentence, current_spoken, asr_text)
        key = self._key(prompt)
        if key in self._cache:
            rec = self._cache[key]
            return Judgement(rec["status"], rec["label"], rec["raw"], rec["response_ms"], cached=True)
        try:
            self._warmup()
            t0 = time.perf_counter()
            response = self.llm._post(self._payload(prompt), stream=False)
            try:
                raw = response.json()["message"]["content"]
            finally:
                response.close()
            response_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:  # bağlantı/HTTP/biçim: ayrı sayılır, önbelleğe alınmaz
            return Judgement("error", None, "", None, error=f"{exc.__class__.__name__}: {exc}")
        label = parse_label(raw)
        result = Judgement("ok" if label else "invalid", label, raw, round(response_ms, 1))
        self._store(key, result)
        return result

    def _store(self, key: str, result: Judgement) -> None:
        rec = {"key": key, "model": self.model, **{k: v for k, v in asdict(result).items() if k not in ("cached", "error")}}
        self._cache[key] = rec
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def decision(j: Judgement) -> str | None:
    """INTERRUPT yalnızca interruption; backchannel/other IGNORE; invalid/error None."""
    if j.status != "ok":
        return None
    return "INTERRUPT" if j.label == "interruption" else "IGNORE"


def main() -> None:
    args = sys.argv[1:] + [None] * 3
    judge = LLMJudge(cache_path=None)
    j = judge.judge(args[0], args[1], args[2])
    print(build_prompt(args[0], args[1], args[2]))
    print(j, f"(ısınma {judge.warmup_ms} ms)")


if __name__ == "__main__":
    main()
