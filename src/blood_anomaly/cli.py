"""Command-line interface for benchmarking, training, and single/batch anomaly prediction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import pandas as pd

from .config import EvaluationConfig, MAX_BATCH_SIZE, UNSUPERVISED_PARAM_GRIDS
from .predict import AnomalyPredictor
from .preprocessing import load_and_prepare_dataframe
from .train import run_full_benchmark_and_train, train_final_artifact


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blood-anomaly",
        description=(
            "Blood Test Anomaly Detection CLI (Non-Diagnostic Research Tool). "
            "Supports nested-CV benchmarking, verified artifact training, and single/batch prediction."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. benchmark
    p_bench = sub.add_parser(
        "benchmark",
        help="Run data audit, Repeated Stratified Nested CV, robustness, XAI, charts, and train final artifact.",
    )
    p_bench.add_argument("--data-path", default="data.csv", help="Path to UCI HCV CSV dataset.")
    p_bench.add_argument("--output-dir", default="images", help="Output directory for PNG charts.")
    p_bench.add_argument(
        "--model-out",
        default="artifacts/blood_anomaly_v2.joblib",
        help="Output path for versioned joblib artifact.",
    )
    p_bench.add_argument(
        "--report-out",
        default="artifacts/benchmark_report.json",
        help="Output path for JSON benchmark report.",
    )
    p_bench.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_bench.add_argument("--outer-splits", type=int, default=5, help="Outer CV folds.")
    p_bench.add_argument("--repeats", type=int, default=3, help="Outer CV repeats.")

    # 2. train
    p_train = sub.add_parser("train", help="Train and persist a verified unsupervised model artifact.")
    p_train.add_argument("--data-path", default="data.csv", help="Path to input dataset CSV.")
    p_train.add_argument(
        "--model",
        default="isolation_forest",
        choices=sorted(UNSUPERVISED_PARAM_GRIDS.keys()),
        help="Unsupervised model family to train.",
    )
    p_train.add_argument(
        "--model-out",
        default="artifacts/blood_anomaly_v2.joblib",
        help="Destination path for .joblib artifact.",
    )
    p_train.add_argument("--seed", type=int, default=42, help="Random seed.")

    # 3. predict-one
    p_one = sub.add_parser("predict-one", help="Predict anomaly score + technical XAI for one JSON record.")
    p_one.add_argument(
        "--model-path",
        default="artifacts/blood_anomaly_v2.joblib",
        help="Path to verified local .joblib model artifact.",
    )
    group = p_one.add_mutually_exclusive_group(required=True)
    group.add_argument("--json", dest="json_payload", help="Inline JSON object string with 11 features.")
    group.add_argument("--input-json", help="Path to JSON file containing a single record object.")
    p_one.add_argument("--no-explain", action="store_true", help="Omit LOFO technical attribution.")

    # 4. predict-batch
    p_batch = sub.add_parser("predict-batch", help="Predict anomaly scores for a CSV batch.")
    p_batch.add_argument(
        "--model-path",
        default="artifacts/blood_anomaly_v2.joblib",
        help="Path to verified local .joblib model artifact.",
    )
    p_batch.add_argument("--input-csv", required=True, help="Path to CSV file with 11 feature columns.")
    p_batch.add_argument("--output-json", default=None, help="Optional path to write JSON predictions.")
    p_batch.add_argument("--explain", action="store_true", help="Include top-3 LOFO attributions per row.")
    p_batch.add_argument(
        "--allow-extra-columns",
        action="store_true",
        help="Ignore extra metadata columns (e.g. sample_id) when scoring CSV.",
    )
    p_batch.add_argument(
        "--max-batch-size",
        type=int,
        default=MAX_BATCH_SIZE,
        help="Maximum allowed rows per batch.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "benchmark":
        cfg = EvaluationConfig(
            n_outer_splits=args.outer_splits,
            n_repeats=args.repeats,
            random_state=args.seed,
        )
        report = run_full_benchmark_and_train(
            data_path=args.data_path,
            output_dir=args.output_dir,
            model_out=args.model_out,
            report_out=args.report_out,
            config=cfg,
        )
        sel = report["benchmark"]["selected_unsupervised_model"]
        m = report["benchmark"]["unsupervised_models"][sel["model_name"]]["metrics"]
        print("=== Blood Test Anomaly Detection — Repeated Stratified Nested CV ===")
        print(
            f"Selected Unsupervised Family: {sel['model_name']} "
            f"(nested votes={sel['nested_fold_votes']})"
        )
        print(
            f"Nested CV Metrics: ROC-AUC={m['roc_auc']['mean']:.4f} "
            f"(95% CI [{m['roc_auc']['ci_low']:.4f}, {m['roc_auc']['ci_high']:.4f}]), "
            f"PR-AUC={m['pr_auc']['mean']:.4f} "
            f"(95% CI [{m['pr_auc']['ci_low']:.4f}, {m['pr_auc']['ci_high']:.4f}]), "
            f"F1={m['f1']['mean']:.4f}, Recall={m['recall']['mean']:.4f}, FPR={m['fpr']['mean']:.4f}"
        )
        print(f"Artifact saved: {report['final_artifact']['model_path']}")
        print(f"Report saved:   {args.report_out}")
        print(f"Charts saved:   {len(report['charts'])} PNG files in {args.output_dir}")
        return 0

    if args.command == "train":
        df = load_and_prepare_dataframe(args.data_path)
        res = train_final_artifact(
            df=df,
            model_name=args.model,
            model_out=args.model_out,
            random_state=args.seed,
        )
        print(
            json.dumps(
                {
                    "status": "trained",
                    "model_name": args.model,
                    "model_path": res["model_path"],
                    "metadata_path": res["metadata_path"],
                    "threshold": round(float(res["threshold"]), 6),
                    "sha256": res["metadata"]["sha256"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "predict-one":
        predictor = AnomalyPredictor(args.model_path)
        if args.json_payload is not None:
            record = json.loads(args.json_payload)
        else:
            record = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
        out = predictor.predict_one(record, include_explanation=not args.no_explain)
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "predict-batch":
        predictor = AnomalyPredictor(args.model_path)
        df = pd.read_csv(args.input_csv)
        out = predictor.predict_batch(
            df,
            include_explanation=args.explain,
            allow_extra_columns=args.allow_extra_columns,
            max_batch_size=args.max_batch_size,
        )
        rendered = json.dumps(out, indent=2)
        if args.output_json:
            out_p = Path(args.output_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(rendered, encoding="utf-8")
        print(rendered)
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
