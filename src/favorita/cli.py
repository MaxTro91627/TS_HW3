from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from favorita.baselines import run_baselines
from favorita.catboost_model import run_catboost
from favorita.config import load_config
from favorita.data import download_competition_data, prepare_processed_datasets
from favorita.diagnostics import build_train_diagnostics
from favorita.evaluation import aggregate_metrics, choose_submission_source, maybe_build_blend
from favorita.hybrid_submission import build_hybrid_submission
from favorita.nhits_model import run_nhits
from favorita.reporting import build_report
from favorita.subset import build_research_subset
from favorita.submission import submit_to_kaggle, write_submission


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Favorita HW3 pipeline")
    parser.add_argument("--config", default="configs/base.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download")
    download.add_argument("--force", action="store_true")

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--sample-series", type=int, default=None)

    subset = subparsers.add_parser("build-research-subset")
    subset.add_argument("--full-config", default="configs/base.yaml")

    train_baselines = subparsers.add_parser("train-baselines")
    train_baselines.add_argument("--sample-series", type=int, default=None)

    train_catboost = subparsers.add_parser("train-catboost")
    train_catboost.add_argument("--skip-final", action="store_true")

    train_nhits = subparsers.add_parser("train-nhits")
    train_nhits.add_argument("--skip-final", action="store_true")

    subparsers.add_parser("evaluate")

    submit = subparsers.add_parser("submit")
    submit.add_argument("--message", default="HW3 Favorita submission")
    submit.add_argument("--file", default=None)
    submit.add_argument("--no-upload", action="store_true")

    hybrid = subparsers.add_parser("build-hybrid-submission")
    hybrid.add_argument("--full-config", default="configs/base.yaml")
    hybrid.add_argument("--subset-predictions", default=None)

    diagnostics = subparsers.add_parser("build-train-plots")
    diagnostics.add_argument("--output-dir", default="results/analysis")

    report = subparsers.add_parser("build-report")
    report.add_argument("--full-config", default="configs/base.yaml")
    report.add_argument("--output", default="output/pdf/favorita_hw3_report.pdf")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)

    if args.command == "download":
        download_competition_data(config, force=args.force)
        return

    if args.command == "prepare":
        prepare_processed_datasets(config, sample_series=args.sample_series)
        return

    if args.command == "build-research-subset":
        full_config = load_config(args.full_config)
        build_research_subset(full_config=full_config, subset_config=config)
        return

    if args.command == "train-baselines":
        run_baselines(config)
        return

    if args.command == "train-catboost":
        run_catboost(config, run_final=not args.skip_final)
        return

    if args.command == "train-nhits":
        run_nhits(config, run_final=not args.skip_final)
        return

    if args.command == "evaluate":
        maybe_build_blend(config)
        aggregate_metrics(config)
        return

    if args.command == "submit":
        if args.file is not None:
            submission_path = Path(args.file).resolve()
        else:
            maybe_build_blend(config)
            selected_model, predictions_path = choose_submission_source(config)
            predictions = pd.read_parquet(predictions_path)
            submission_path = write_submission(config, predictions=predictions)
            print(f"Selected model: {selected_model}")
        if not args.no_upload:
            response = submit_to_kaggle(config, submission_path=submission_path, message=args.message)
            print(response)
        else:
            print(submission_path)
        return

    if args.command == "build-hybrid-submission":
        full_config = load_config(args.full_config)
        subset_path = Path(args.subset_predictions).resolve() if args.subset_predictions else None
        path = build_hybrid_submission(full_config, subset_prediction_path=subset_path)
        print(path)
        return

    if args.command == "build-train-plots":
        paths = build_train_diagnostics(config=config, output_dir=args.output_dir)
        for path in paths:
            print(path)
        return

    if args.command == "build-report":
        path = build_report(
            full_config_path=args.full_config,
            research_config_path=args.config,
            output_path=args.output,
        )
        print(path)
        return

    parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
