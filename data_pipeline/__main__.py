"""Veri hattı komutları: python -m data_pipeline <adım> [--backend real|fake] [--only K ...] [--force]

Adımlar sırayla: prepare, diarize, candidates, transcribe, autolabel, features.
Her adım tüm (izinli) kaynaklarda çalışır; hazır olanlar atlanır, yarıda
kalan komut tekrar çalıştırılınca kaldığı kaynaktan devam eder.
"""

import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_pipeline import steps  # noqa: E402
from modules import features as ft  # noqa: E402
from data_pipeline.sources import load_sources, report_skipped  # noqa: E402

SOURCE_STEPS = {
    "prepare": lambda root, s, a: steps.prepare(root, s, a.force),
    "diarize": lambda root, s, a: steps.diarize(root, s, a.backend, a.force),
    "candidates": lambda root, s, a: steps.candidates(root, s, a.force),
    "transcribe": lambda root, s, a: steps.transcribe(root, s, a.backend, a.force),
    "autolabel": lambda root, s, a: steps.autolabel(root, s, a.force),
    "features": lambda root, s, a: steps.features(root, s, a.backend, a.force),
}


def run_source_step(name: str, args) -> int:
    root = args.data_dir
    sources, skipped = load_sources(root)
    report_skipped(skipped)
    if args.only:
        unknown = set(args.only) - {s.source_id for s in sources}
        if unknown:
            raise SystemExit(f"--only: işlenebilir kaynak değil: {sorted(unknown)}")
        sources = [s for s in sources if s.source_id in args.only]
    failed = 0
    for s in sources:
        try:
            print(f"{name} {s.source_id}: {SOURCE_STEPS[name](root, s, args)}")
        except Exception as exc:  # bir kaynağın hatası diğerlerini durdurmaz; çıkış kodu hata
            failed += 1
            print(f"HATA {name} {s.source_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
            if args.verbose:
                traceback.print_exc()
    return 1 if failed else 0


def _sources(args) -> list:
    sources, skipped = load_sources(args.data_dir)
    report_skipped(skipped)
    return [s for s in sources if not args.only or s.source_id in args.only]


def cmd_split(args) -> int:
    from data_pipeline import dataset, split
    from data_pipeline.common import data_dir, write_json

    samples = []
    for s in _sources(args):
        for utt, (label, _) in dataset.load_labels(args.data_dir, s.source_id, args.labels).items():
            samples.append({"source": s.source_id, "id": utt, "label": label})
    p = split.plan(samples, seed=args.seed)
    p["labels"] = args.labels
    p["candidates_fp"] = _cands_fp(args)
    out = data_dir(args.data_dir) / "splits" / f"{args.name}.json"
    write_json(out, p)
    print(f"bölme: {out}  boyut {p['sizes']}  oran {p['fractions']}  test {p['test_counts']}")
    for w in p["warnings"]:
        print(f"uyarı: {w}")
    if not p["ok"]:
        print("KOŞULLAR SAĞLANMADI (gevşetilmedi):")
        for d in p["deficits"]:
            print(f"  - {d}")
        return 1
    return 0


def _cands_fp(args) -> dict:
    from data_pipeline.common import read_json
    from data_pipeline.steps import paths

    return {s.source_id: read_json(paths(args.data_dir, s.source_id)["cands"])["input"] for s in _sources(args)
            if paths(args.data_dir, s.source_id)["cands"].exists()}


def _split_only(args) -> dict | None:
    if not args.split:
        return None
    from data_pipeline import dataset, split
    from data_pipeline.common import data_dir, read_json

    p = read_json(data_dir(args.data_dir) / "splits" / f"{args.split}.json")
    now = _cands_fp(args)
    stale = sorted(sid for sid, fp in p.get("candidates_fp", {}).items() if now.get(sid) != fp)
    if stale or "candidates_fp" not in p:
        raise SystemExit(f"bölme {args.split} eski adaylara ait ({', '.join(stale) or 'parmak izi yok'}): "
                         f"adaylar yeniden üretilmiş; 'split'i yeniden çalıştırın")
    if args.part == "test":
        if not p["ok"]:
            raise SystemExit(f"bölme {args.split} koşulları sağlamıyor: {p['deficits']}")
        if args.labels != "auto":  # nihai test kümesi: koşullar ELLE etiketlerle yeniden denetlenir
            labels = {sid: {u: lab for u, (lab, _) in dataset.load_labels(args.data_dir, sid, args.labels).items()}
                      for sid in p["test_samples"]}
            bad = split.verify(p, labels)
            if bad:
                raise SystemExit("test kümesi elle etiketlerle koşulları SAĞLAMIYOR (gevşetilmedi):\n  - "
                                 + "\n  - ".join(bad))
        return {sid: set(ids) for sid, ids in p["test_samples"].items()}
    return {sid: None for sid, part in p["assignment"].items() if part == args.part}  # None: kaynağın tamamı


def cmd_dataset(args) -> int:
    from data_pipeline import dataset

    only = _split_only(args)
    r = dataset.build(args.data_dir, _sources(args), args.name, args.labels, tuple(args.exclude_features), only=only,
                      note=f"bölme {args.split}:{args.part}" if args.split else "")
    print(f"veri kümesi: {r['dir']} ({r['n']} satır; W750 etiket {r['summary']}; atlanan {r['skipped']})")
    for w in r["warnings"]:
        print(f"UYARI: {w}")
    print(f"kestirme denetimi: {r['dir'] / 'audit.md'}")
    print(f"eğitim (ayrı süreç): python tools/train_classifier.py --from-dataset {r['dir']}")
    return 0


def _names(path) -> list:
    return [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()] if path else []


def cmd_cloud(args) -> int:
    from data_pipeline import cloud_check

    r = cloud_check.run(args.data_dir, _sources(args), args.run, _names(args.names_file), send=args.send,
                        provider=args.provider)
    e = r["estimate"]
    print(f"{'GÖNDERİLDİ' if r['sent'] else 'KURU ÇALIŞTIRMA (gönderilmedi)'}: {e['requests']} istek -> "
          f"{r['dir'] / 'requests.jsonl'}")
    print(f"tahmini: {e['input_tokens_est']} girdi + {e['output_tokens_est']} çıktı token; maliyet "
          f"{e['cost_est'] if e['cost_est'] is not None else '?'} ({e['note']})")
    return 0


def cmd_cloud_compare(args) -> int:
    from data_pipeline import cloud_check

    r = cloud_check.compare(args.data_dir, _sources(args), args.run)
    print(f"karşılaştırılan {r['n']}, uyuşan {r['agree']}, anlaşmazlık {r['disagree']} -> {r['path']}")
    return 0


def cmd_label(args) -> int:
    from data_pipeline import labeling
    from data_pipeline.common import data_dir, read_json

    test = None
    if args.split:
        test = read_json(data_dir(args.data_dir) / "splits" / f"{args.split}.json")["test_samples"]
    for s in _sources(args):
        if test is not None and s.source_id not in test:
            continue
        labeling.label_source(args.data_dir, s.source_id, args.labeler, None if test is None else set(test[s.source_id]))
    return 0


def cmd_kappa(args) -> int:
    from data_pipeline import labeling

    r = labeling.kappa(args.data_dir, *args.labelers)
    print(f"{args.labelers[0]} x {args.labelers[1]}: ortak {r['n']} örnek, uyum {r['agree']}, kappa {r['kappa']}")
    if not r["enough"]:
        print(f"YETERSİZ: en az {labeling.MIN_KAPPA_N} ortak örnek gerekir ({r['missing']} eksik)")
        return 1
    return 0


def cmd_pilot(args) -> int:
    from data_pipeline import pilot

    r = pilot.run(args.data_dir, _sources(args), args.backend, label_s=args.label_s)
    print(f"pilot: kesinlik {r['precision']}, duyarlılık {r['recall']}, etiket uyumu {r['label_agreement']}")
    print(f"rapor: {pilot.data_dir(args.data_dir) / 'pilot' / 'pilot.md'}")
    return 0


def cmd_share(args) -> int:
    from data_pipeline import share

    r = share.export(args.data_dir, _sources(args), args.name, args.labels)
    print(f"paylaşım: {r['path']} ({r['n']} satır; yalnızca {', '.join(share.FIELDS)}; doğrulandı)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m data_pipeline", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    for name in SOURCE_STEPS:
        sp = sub.add_parser(name)
        sp.add_argument("--backend", choices=("real", "fake"), default="real",
                        help="real: pyannote/whisper/silero; fake: yan dosyalar (yapay deneme, test)")
        sp.add_argument("--only", nargs="+", help="yalnızca bu kaynaklar")
        sp.add_argument("--force", action="store_true", help="hazır olsa da yeniden üret")
    sp = sub.add_parser("dataset", help="özellik + etiket -> data/datasets/<ad> (+ kestirme denetimi)")
    sp.add_argument("--name", required=True)
    sp.add_argument("--labels", default="auto", help="auto ya da etiketleyici adı (data/labels/<kaynak>_<ad>.csv)")
    sp.add_argument("--exclude-features", nargs="*", default=[], choices=sorted(ft.DROP_GROUPS),
                    help="modelden çıkarılacak gruplar; doğal veride varsayılan hiçbiri (konum açık)")
    sp.add_argument("--only", nargs="+")
    sp.add_argument("--split", help="data/splits/<ad>.json bölmesinden yalnızca --part bölümü")
    sp.add_argument("--part", choices=("train", "val", "test"), default="train")
    sp = sub.add_parser("split", help="kaynak bazında bölme + test kümesi koşulları (gevşetilmez)")
    sp.add_argument("--name", required=True)
    sp.add_argument("--labels", default="auto", help="auto ya da etiketleyici adı")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--only", nargs="+")
    sp = sub.add_parser("label", help="kör elle etiketleme (tools/label_session); otomatik etiket gösterilmez")
    sp.add_argument("--labeler", required=True)
    sp.add_argument("--split", help="yalnızca bu bölmenin test örnekleri")
    sp.add_argument("--only", nargs="+")
    sp = sub.add_parser("kappa", help="iki etiketleyicinin ortak örneklerinde Cohen kappa (en az 100)")
    sp.add_argument("--labelers", nargs=2, required=True)
    sp = sub.add_parser("pilot", help="ayrı kanallı kayıtta temiz x karışık karşılaştırma raporu")
    sp.add_argument("--backend", choices=("real", "fake"), default="real")
    sp.add_argument("--label-s", type=float, default=20.0, help="VARSAYIM: elle etiket başına saniye")
    sp.add_argument("--only", nargs="+")
    sp = sub.add_parser("share", help="paylaşım çıktısı: yalnızca bağlantı, zaman damgası, etiket (doğrulanır)")
    sp.add_argument("--name", required=True)
    sp.add_argument("--labels", required=True, help="etiketleyici adı (elle doğrulanmış) ya da auto")
    sp.add_argument("--only", nargs="+")
    sp = sub.add_parser("cloud", help="bulut ikinci kontrol: varsayılan KURU ÇALIŞTIRMA (dosyaya yazar, göndermez)")
    sp.add_argument("--run", required=True, help="çalışma adı (data/cloud/<ad>/)")
    sp.add_argument("--names-file", type=Path, help="metinden çıkarılacak kişi adları (satır başına bir)")
    sp.add_argument("--send", action="store_true", help="gönder (CLOUD_CHECK_ENABLED=1 ve sağlayıcı gerekir)")
    sp.add_argument("--provider", default=None)
    sp.add_argument("--only", nargs="+")
    sp = sub.add_parser("cloud-compare", help="bulut yanıtları x otomatik etiket -> öncelikli inceleme listesi")
    sp.add_argument("--run", required=True)
    sp.add_argument("--only", nargs="+")
    for sp in sub.choices.values():
        sp.add_argument("--data-dir", type=Path, default=None, help="varsayılan DATA_DIR (config)")
        sp.add_argument("--verbose", action="store_true")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.step in SOURCE_STEPS:
        return run_source_step(args.step, args)
    if args.step == "dataset":
        return cmd_dataset(args)
    if args.step == "share":
        return cmd_share(args)
    if args.step == "pilot":
        return cmd_pilot(args)
    if args.step == "label":
        return cmd_label(args)
    if args.step == "kappa":
        return cmd_kappa(args)
    if args.step == "split":
        return cmd_split(args)
    if args.step == "cloud":
        return cmd_cloud(args)
    if args.step == "cloud-compare":
        return cmd_cloud_compare(args)
    raise SystemExit(f"bilinmeyen adım {args.step}")


if __name__ == "__main__":
    sys.exit(main())
