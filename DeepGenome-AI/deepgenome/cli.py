"""Command line entry point: `deepgenome <command>`."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from deepgenome import faces


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="deepgenome", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, text: str) -> argparse.ArgumentParser:
        return commands.add_parser(
            name, help=text, formatter_class=argparse.ArgumentDefaultsHelpFormatter
        )

    p = add("download-landmarker", "download the MediaPipe face model")
    p.add_argument("--landmarker", type=Path, default=faces.DEFAULT_LANDMARKER)

    p = add("prepare", "extract faces and movement from a dataset")
    p.add_argument("--ffpp", type=Path, help="folder holding original/, Deepfakes/, ...")
    p.add_argument("--celebdf", type=Path, help="folder holding List_of_testing_videos.txt")
    p.add_argument("--out", type=Path, default=Path("cache"))
    p.add_argument("--landmarker", type=Path, default=faces.DEFAULT_LANDMARKER)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--groups", type=int, help="trial run: groups of people per split")

    p = add("train-visual", "train the visual model")
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("models/visual.pt"))
    p.add_argument("--backbone", choices=["clip", "efficientnet"], default="clip")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-pairs", type=int, default=16)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)

    p = add("train-abr", "train ABR on real videos")
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("models/abr.pt"))
    p.add_argument("--epochs", type=int, default=60)

    for name in ("visual", "abr"):
        p = add(f"test-{name}", f"evaluate the {name} model on held-out people")
        p.add_argument("--cache", type=Path, default=Path("cache"))
        p.add_argument("--model", type=Path, default=Path(f"models/{name}.pt"))
        p.add_argument("--out", type=Path, default=Path(f"results/{name}.json"))

    p = add("analyze", "analyse one video and write a report")
    p.add_argument("video", type=Path)
    p.add_argument("--visual", type=Path, default=Path("models/visual.pt"))
    p.add_argument("--abr", type=Path, default=Path("models/abr.pt"))
    p.add_argument("--voice", type=Path, default=Path("models/svm_audio.pkl"))
    p.add_argument("--landmarker", type=Path, default=faces.DEFAULT_LANDMARKER)
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--max-seconds", type=float, default=120.0)
    return parser


def run_prepare(args: argparse.Namespace) -> None:
    import pandas as pd

    from deepgenome import data

    parts = []
    if args.ffpp:
        parts.append(data.ff_manifest(args.ffpp))
    if args.celebdf:
        parts.append(data.celebdf_manifest(args.celebdf))
    if not parts:
        raise SystemExit("Give at least one of --ffpp or --celebdf")
    manifest = pd.concat(parts, ignore_index=True)
    if args.groups:
        manifest = data.limit_groups(manifest, args.groups)
    faces.download_landmarker(args.landmarker)
    data.prepare(manifest, args.out, args.landmarker, workers=args.workers)


def run_analyze(args: argparse.Namespace) -> None:
    from deepgenome.pipeline import analyze, write_outputs

    if not args.video.is_file():
        raise SystemExit(f"Video not found: {args.video}")
    files, visual, abr = {}, None, None
    if args.visual.exists():
        from deepgenome.visual import VisualDetector

        visual, files["visual"] = VisualDetector(args.visual), args.visual
    else:
        print(f"No visual model at {args.visual}: the face will not be checked")
    if args.abr.exists():
        from deepgenome.abr import ABRDetector

        abr, files["abr"] = ABRDetector(args.abr), args.abr
    voice_model = None
    if args.voice.exists():
        from deepgenome.voice import VoiceDetector

        voice_model, files["voice"] = VoiceDetector(args.voice), args.voice
    else:
        print(f"No voice model at {args.voice}: the voice will not be checked")
    tracker = faces.MediaPipeTracker(faces.download_landmarker(args.landmarker))
    try:
        evidence, top = analyze(
            args.video,
            tracker,
            visual,
            abr,
            voice_model,
            max_seconds=args.max_seconds,
            model_files=files,
        )
    finally:
        tracker.close()
    folder = args.out / f"{args.video.stem}_{evidence['file']['sha256'][:8]}"
    _, report = write_outputs(evidence, top, folder)
    print(f"{evidence['assessment']['verdict'].capitalize()}: {evidence['assessment']['reason']}")
    print(f"Report: {report}")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    result = None
    if args.command == "download-landmarker":
        print(faces.download_landmarker(args.landmarker))
    elif args.command == "prepare":
        run_prepare(args)
    elif args.command == "analyze":
        run_analyze(args)
    elif args.command == "train-visual":
        from deepgenome import visual

        result = visual.train(
            args.cache, args.out, args.backbone, args.epochs, args.batch_pairs,
            workers=args.workers,
        )  # fmt: skip
    elif args.command == "train-abr":
        from deepgenome import abr

        result = abr.train(args.cache, args.out, args.epochs)
    elif args.command == "test-visual":
        from deepgenome import visual

        result = visual.test(args.model, args.cache, args.out)
    elif args.command == "test-abr":
        from deepgenome import abr

        result = abr.test(args.model, args.cache, args.out)
    if result is not None:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
