"""Otomatik etiketin ikinci kontrolü: bulut dil modeli (sağlayıcıdan bağımsız arayüz).

- SES GİTMEZ: yalnızca metin (kişisel bilgiler redact.py ile çıkarılmış) ve zaman bilgisi.
  Otomatik etiket de GİTMEZ (bağımsız ikinci görüş).
- VARSAYILAN KAPALI ve KURU ÇALIŞTIRMA: `cloud` komutu gidecek isteklerin tam
  metnini data/cloud/<çalışma>/requests.jsonl'e yazar, tahmini maliyeti verir ve
  GÖNDERMEZ. Gönderim için hem CLOUD_CHECK_ENABLED=1 hem --send hem kayıtlı bir
  sağlayıcı gerekir. Bu depoda gerçek sağlayıcı YOK (yalnızca testler için "fake");
  eklemek için Provider arayüzünü uygulayıp PROVIDERS'a kaydedin (etik kurul ve
  kurumun veri işleme koşulları sağlandıktan sonra).
- `cloud-compare`: yanıtlar (responses.jsonl: {"id", "label"}) ile otomatik etiketi
  karşılaştırır; anlaşmazlıklar, sonra şüpheliler öncelikli inceleme listesine
  (review_priority.csv; metin içermez) yazılır.
"""

import json
import math
from pathlib import Path

from data_pipeline.common import SETTINGS, atomic_write_text, data_dir, read_json, write_csv, write_json
from data_pipeline.redact import redact
from data_pipeline.steps import paths

LABELS = ("backchannel", "interruption", "other", "unclear")
AFTER_S = 3.0  # dinleyici dönüşünden sonra bu kadar metin (etiket geleceğe bakabilir)
CHARS_PER_TOKEN = 3.0  # Türkçe için muhafazakâr tahmin (gerçek sayım sağlayıcıya göre değişir)
OUTPUT_TOKENS = 20
PROMPT = (
    "Aşağıda Türkçe bir konuşmadan bir kesit var. 'Konuşan' sözü elinde tutan kişi, 'Dinleyici' "
    "onun konuşması sırasında ya da kısa duraksamasında ses çıkaran kişi. Dinleyicinin bu sesi "
    "hangisidir? backchannel (geri bildirim: konuşanı onaylar, sözü almak istemez), interruption "
    "(söz kesme: sözü almak ister), other (gülme, öksürme, gürültü), unclear (karar verilemiyor). "
    "Kişisel bilgiler [AD], [TELEFON] gibi işaretlerle çıkarılmıştır. Yalnızca JSON döndürün: "
    '{"label": "<backchannel|interruption|other|unclear>"}'
)


class Provider:
    """Arayüz: classify(istekler) -> [{"id", "label"}]. Gerçek uygulama ağ çağrısı yapar."""

    name = "abstract"

    def classify(self, requests: list) -> list:
        raise NotImplementedError


class FakeProvider(Provider):
    """Testler için: verilen kurala göre etiket döndürür, ağa çıkmaz."""

    name = "fake"

    def __init__(self, rule=None):
        self.rule = rule or (lambda req: "backchannel")
        self.seen = []

    def classify(self, requests: list) -> list:
        self.seen.extend(requests)
        return [{"id": r["id"], "label": self.rule(r)} for r in requests]


PROVIDERS = {"fake": FakeProvider}  # gerçek sağlayıcı bu depoda yok


def _tagged(words: list, turns: list, main: str, listener: str, a: float, b: float, names=()) -> str:
    """Konuşmacı etiketli metin; kişisel bilgi her konuşma parçasında AYRI çıkarılır (etiketler bozulmaz)."""
    def who(w):
        mid = (w["start"] + w["end"]) / 2
        spk = {x["speaker"] for x in turns if x["start"] <= mid <= x["end"]}
        return "Konuşan" if spk == {main} else "Dinleyici" if spk == {listener} else "Belirsiz"

    runs = []
    for w in words:
        if a <= w["start"] and w["end"] <= b:
            tag = who(w)
            if runs and runs[-1][0] == tag:
                runs[-1][1].append(w["word"])
            else:
                runs.append((tag, [w["word"]]))
    return "\n".join(f"{tag}: {redact(' '.join(ws), names)}" for tag, ws in runs)


def build_requests(root: Path, sources: list, names=()) -> list:
    reqs = []
    for s in sources:
        p = paths(root, s.source_id)
        cands = read_json(p["cands"])["candidates"]
        tr = read_json(p["trans"])
        turns = read_json(p["diar"])["turns"]
        for c in cands:
            t, b_end = c["onset_s"], c["listener_end_s"]
            li = tr["candidates"][str(c["cand_id"])]["listener"]
            lis = li.get("listener_text", li["text"])
            reqs.append({
                "id": f"{s.source_id}:{c['cand_id']}",
                "before": _tagged(tr["words"], turns, c["main"], c["listener"], t - 8.0, t, names),
                "listener": redact(lis, names),
                "after": _tagged(tr["words"], turns, c["main"], c["listener"], b_end, b_end + AFTER_S, names),
                # örtüşmede ana konuşmacıyla karışan, kime ait olduğu ayrılamayan metin (ayrı gösterilir)
                "overlap_mixed": redact(li["text"], names) if li.get("n_mixed") else "",
                "timing": {"overlap_ms": round(c["overlap_s"] * 1000), "listener_ms": round((b_end - t) * 1000),
                           "kind": c["kind"]},
            })
    return reqs


def estimate(requests: list, price_in: float, price_out: float) -> dict:
    chars = sum(len(PROMPT) + len(json.dumps(r, ensure_ascii=False)) for r in requests)
    tin = math.ceil(chars / CHARS_PER_TOKEN)
    tout = OUTPUT_TOKENS * len(requests)
    priced = price_in > 0 or price_out > 0
    return {"requests": len(requests), "input_tokens_est": tin, "output_tokens_est": tout,
            "cost_est": round(tin / 1e6 * price_in + tout / 1e6 * price_out, 4) if priced else None,
            "note": "token sayısı karakter/3 ile kaba tahmin" + ("" if priced else
                                                                "; fiyat girilmedi (CLOUD_PRICE_IN_PER_M/OUT)")}


def _onsets(root: Path, sources: list) -> list:
    return [c["onset_s"] for s in sources for c in read_json(paths(root, s.source_id)["cands"])["candidates"]]


def run(root: Path, sources: list, run_name: str, names=(), send: bool = False, provider: str | None = None,
        enabled: bool | None = None, provider_obj=None) -> dict:
    out = data_dir(root) / "cloud" / run_name
    reqs = build_requests(root, sources, names)
    est = estimate(reqs, SETTINGS.cloud_price_in_per_m, SETTINGS.cloud_price_out_per_m)
    lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reqs)
    atomic_write_text(out / "requests.jsonl", lines)
    # buluta GİTMEZ: kimlik -> onset (aday numarası değişirse yanıtlar yanlış olaya bağlanmasın)
    write_json(out / "index.json", {r["id"]: o for r, o in zip(reqs, _onsets(root, sources))})
    atomic_write_text(out / "prompt.txt", PROMPT + "\n")
    write_json(out / "estimate.json", est)
    result = {"dir": out, "estimate": est, "sent": False}
    if not send:
        return result  # kuru çalıştırma
    enabled = SETTINGS.cloud_check_enabled if enabled is None else enabled
    if not enabled:
        raise RuntimeError("bulut kontrolü kapalı (CLOUD_CHECK_ENABLED=1 değil); istekler yalnızca dosyaya yazıldı")
    prov = provider_obj or (PROVIDERS[provider]() if provider in PROVIDERS else None)
    if prov is None:
        raise RuntimeError(f"sağlayıcı yok: {provider!r} (kayıtlı: {sorted(PROVIDERS)}); bu depoda gerçek sağlayıcı yok")
    responses = prov.classify(reqs)
    atomic_write_text(out / "responses.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in responses))
    result["sent"] = True
    return result


def compare(root: Path, sources: list, run_name: str) -> dict:
    out = data_dir(root) / "cloud" / run_name
    resp_path = out / "responses.jsonl"
    if not resp_path.exists():
        raise RuntimeError(f"yanıt yok: {resp_path} (kuru çalıştırmada gönderilmedi)")
    cloud = {}
    for line in resp_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            cloud[r["id"]] = r.get("label") if r.get("label") in LABELS else "invalid"
    index = read_json(out / "index.json") if (out / "index.json").exists() else {}
    rows = []
    for s in sources:
        for x in read_json(paths(root, s.source_id)["labels"])["labels"]:
            k = f"{s.source_id}:{x['cand_id']}"
            if k in cloud and (k not in index or abs(index[k] - x["onset_s"]) > 1e-3):
                raise RuntimeError(f"{k}: yanıt güncel adayla eşleşmiyor (adaylar yeniden üretilmiş); bulutu yeniden çalıştırın")
            key = f"{s.source_id}:{x['cand_id']}"
            cl = cloud.get(key, "missing")
            disagree = cl not in ("missing",) and cl != x["label"]
            rows.append({"source_id": s.source_id, "cand_id": x["cand_id"], "onset_s": round(x["onset_s"], 3),
                         "auto_label": x["label"], "cloud_label": cl, "disagree": int(disagree),
                         "suspicious": int(bool(x["suspicious"])), "priority": 0 if disagree else 1 if x["suspicious"] else 2})
    rows.sort(key=lambda r: (r["priority"], r["source_id"], r["cand_id"]))
    write_csv(out / "review_priority.csv", rows, list(rows[0]) if rows else ["source_id"])
    n = sum(r["cloud_label"] not in ("missing", "invalid") for r in rows)
    agree = sum(r["cloud_label"] == r["auto_label"] for r in rows)
    return {"path": out / "review_priority.csv", "n": n, "agree": agree, "disagree": sum(r["disagree"] for r in rows)}
