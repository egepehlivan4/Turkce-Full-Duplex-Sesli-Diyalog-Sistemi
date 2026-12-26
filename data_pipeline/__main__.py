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
    for sp in sub.choices.values():
        sp.add_argument("--data-dir", type=Path, default=None, help="varsayılan DATA_DIR (config)")
        sp.add_argument("--verbose", action="store_true")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.step in SOURCE_STEPS:
        return run_source_step(args.step, args)
    raise SystemExit(f"bilinmeyen adım {args.step}")


if __name__ == "__main__":
    sys.exit(main())
