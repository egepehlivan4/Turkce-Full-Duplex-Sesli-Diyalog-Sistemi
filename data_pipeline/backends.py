"""Model gerektiren işlemlerin arayüzleri ve sahte sürümleri.

Gerçek arka uçlar (pyannote, faster-whisper, silero/tiny) TEMBEL içe aktarılır:
yalnızca `--backend real` ile bir adım çalışınca yüklenir. Sahte arka uçlar
("fake") kaynak dosyasının yanındaki yan dosyaları okur (yapay seslerde
üreteç yazar; bkz. data_pipeline/synthetic.py):
  <ses>.diar.json   [{"speaker", "start", "end"}]        (konuşmacı ayrıştırma)
  <ses>.words.json  [{"start", "end", "word"}] ve        (metin)
                    [{"start", "end", "event": "gulme"}] (konuşma dışı ses)
Sahte metin, istenen ses aralığının İÇİNDE KALAN kelimeleri döndürür: aralık
dışındaki (gelecekteki) metni göremez.

Tiny ve VAD canlıdakiyle AYNI koddan geçer (gerçek arka uç):
  tiny = modules.asr.ASR.transcribe_partial, VAD = modules.vad.VAD (20 ms chunk).
"""

import math
import os
from pathlib import Path

import numpy as np

from data_pipeline.common import SETTINGS, SR, read_json

# --- konuşmacı ayrıştırma ---------------------------------------------------


class PyannoteDiarizer:
    """pyannote.audio 4.x; EXCLUSIVE OLMAYAN çıktı (örtüşen konuşma korunur)."""

    name = "pyannote"

    def __init__(self, model: str | None = None):
        self.model = model or SETTINGS.data_diarization_model
        self._pipeline = None

    def _load(self):
        if self._pipeline is None:
            token = os.environ.get(SETTINGS.data_hf_token_env)
            if not token:
                raise RuntimeError(f"Hugging Face erişim anahtarı yok: {SETTINGS.data_hf_token_env} ortam "
                                   f"değişkenini ayarlayın ({self.model} lisansını kabul ettikten sonra)")
            from pyannote.audio import Pipeline  # yalnızca gerçek arka uçta

            self._pipeline = Pipeline.from_pretrained(self.model, token=token)
        return self._pipeline

    def diarize(self, wav_path: Path, source_path: Path) -> list:
        out = self._load()(str(wav_path))
        # 4.x: DiarizeOutput.speaker_diarization örtüşmeyi korur;
        # exclusive_speaker_diarization KULLANILMAZ.
        ann = getattr(out, "speaker_diarization", out)
        return [{"speaker": str(spk), "start": float(seg.start), "end": float(seg.end)}
                for seg, _, spk in ann.itertracks(yield_label=True)]


class SidecarDiarizer:
    name = "fake"

    def diarize(self, wav_path: Path, source_path: Path) -> list:
        side = Path(str(source_path) + ".diar.json")
        if not side.exists():
            raise FileNotFoundError(f"sahte arka uç: yan dosya yok {side}")
        return [{"speaker": str(t["speaker"]), "start": float(t["start"]), "end": float(t["end"])}
                for t in read_json(side)]


# --- kelime zaman damgalı metin ----------------------------------------------


class WhisperTranscriber:
    """faster-whisper (DATA_ASR_MODEL), word_timestamps=True. Çağrı yalnızca
    verilen ses parçasını görür; zamanlar start_s'ye eklenerek mutlak döner."""

    name = "whisper"

    def __init__(self, model_size: str | None = None):
        self.model_size = model_size or SETTINGS.data_asr_model
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self.model_size, device="cpu", compute_type=SETTINGS.asr_compute_type)
        return self._model

    def transcribe(self, audio: np.ndarray, start_s: float, source_path: Path | None = None,
                   partial_words: bool = False) -> dict:
        if len(audio) < SR // 10:
            return {"words": [], "text": "", "no_speech_prob": 1.0}
        segs, _ = self._load().transcribe(audio.astype(np.float32), language=SETTINGS.asr_language,
                                          word_timestamps=True, condition_on_previous_text=False)
        segs = list(segs)
        words = [{"start": start_s + w.start, "end": start_s + w.end, "word": w.word.strip(),
                  "prob": float(w.probability)} for s in segs for w in (s.words or [])]
        nsp = float(np.mean([s.no_speech_prob for s in segs])) if segs else 1.0
        return {"words": words, "text": " ".join(s.text.strip() for s in segs).strip(), "no_speech_prob": nsp}


class SidecarTranscriber:
    name = "fake"

    def __init__(self):
        self._cache = {}

    def _items(self, source_path: Path) -> list:
        key = str(source_path)
        if key not in self._cache:
            side = Path(key + ".words.json")
            if not side.exists():
                raise FileNotFoundError(f"sahte arka uç: yan dosya yok {side}")
            self._cache[key] = read_json(side)
        return self._cache[key]

    def transcribe(self, audio: np.ndarray, start_s: float, source_path: Path | None = None,
                   partial_words: bool = False) -> dict:
        """Varsayılan: yalnızca TAMAMI aralıkta olan kelimeler (özellik tarafı, katı nedensel).
        partial_words: yarısından fazlası aralıkta olanlar da (yalnızca etiket parçası; gerçek
        whisper yarım kelimeyi de yazar, ayrıştırma sınırı ±40 ms kayabilir)."""
        end_s = start_s + len(audio) / SR

        def keep(x):
            if partial_words:
                ov = min(x["end"], end_s) - max(x["start"], start_s)
                return ov > 0.5 * (x["end"] - x["start"])
            return x["start"] >= start_s - 1e-6 and x["end"] <= end_s + 1e-6

        inside = [x for x in self._items(source_path) if keep(x)]
        words = [{"start": x["start"], "end": x["end"], "word": x["word"], "prob": 0.9} for x in inside if "word" in x]
        if words:
            nsp = 0.05
        elif any("event" in x for x in inside):
            nsp = 0.9  # konuşma dışı ses, metin yok
        else:
            nsp = 0.95 if float(np.sqrt(np.mean(audio ** 2))) < 1e-3 else 0.3  # sessizlik ya da tanınmayan ses
        return {"words": words, "text": " ".join(w["word"] for w in words), "no_speech_prob": nsp}


# --- karar tiny'si ve VAD (özellikler; canlıyla aynı kod) ---------------------


class LiveTiny:
    """Canlıdaki karar tiny'si: ASR.transcribe_partial (beam 1, temperature 0, max_new_tokens)."""

    name = "tiny"

    def __init__(self):
        from modules.asr import ASR

        self._asr = ASR(model_size=SETTINGS.asr_partial_model)
        self._asr.transcribe_partial(np.zeros(SR, dtype=np.float32), SR)  # ısınma

    def transcribe(self, audio: np.ndarray, start_s: float, source_path: Path | None = None):
        return self._asr.transcribe_partial(audio, SR)


class SidecarTiny:
    name = "fake"

    def __init__(self):
        self._t = SidecarTranscriber()

    def transcribe(self, audio: np.ndarray, start_s: float, source_path: Path | None = None):
        from modules.asr import TranscriptionResult

        r = self._t.transcribe(audio, start_s, source_path)
        return TranscriptionResult(text=r["text"], no_speech_prob=r["no_speech_prob"], avg_logprob=-0.3)


CHUNK = 320  # canlıdaki mikrofon chunk'ı (20 ms)


def stream_vad(audio: np.ndarray, vad) -> list:
    """Sesi canlıdaki gibi 20 ms chunk'larla akıtır -> [(pencere_sonu_ms, olasılık)].
    Nedensel: her olasılık yalnızca o ana kadarki sese bağlı."""
    probs = []
    for i in range(0, len(audio) - CHUNK + 1, CHUNK):
        vad.feed(audio[i : i + CHUNK])
        probs.extend(vad.window_probs)
    return probs


class LiveVad:
    name = "silero"

    def probs(self, audio: np.ndarray) -> list:
        from modules.vad import VAD

        return stream_vad(audio, VAD())


class EnergyVad:
    """Sahte VAD: 512 örneklik pencere enerjisinden olasılık (nedensel)."""

    name = "fake"

    def probs(self, audio: np.ndarray) -> list:
        out = []
        for i in range(0, len(audio) - 512 + 1, 512):
            db = 20 * math.log10(float(np.sqrt(np.mean(audio[i : i + 512] ** 2))) + 1e-9)
            out.append(((i + 512) / SR * 1000.0, float(min(1.0, max(0.0, (db + 45.0) / 15.0)))))
        return out


def make(kind: str, backend: str):
    table = {
        ("diarizer", "real"): PyannoteDiarizer, ("diarizer", "fake"): SidecarDiarizer,
        ("transcriber", "real"): WhisperTranscriber, ("transcriber", "fake"): SidecarTranscriber,
        ("tiny", "real"): LiveTiny, ("tiny", "fake"): SidecarTiny,
        ("vad", "real"): LiveVad, ("vad", "fake"): EnergyVad,
    }
    if (kind, backend) not in table:
        raise ValueError(f"bilinmeyen arka uç: {kind}/{backend}")
    return table[(kind, backend)]()
