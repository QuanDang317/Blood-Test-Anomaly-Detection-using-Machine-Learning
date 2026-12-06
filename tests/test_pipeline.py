"""Tests for leak-free blood test anomaly detection pipeline and headless charts."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import anomaly_detection as ad  # noqa: E402

DATA_PATH = PROJECT_ROOT / "data.csv"


def test_zero_train_test_overlap_and_healthy_only_train() -> None:
    df = ad.load_and_prepare_dataframe(DATA_PATH)
    splits = ad.split_dataset(df, random_state=42)

    split_sets = [
        set(splits.train_healthy.index),
        set(splits.val_healthy.index),
        set(splits.test_healthy.index),
        set(splits.val_diseased.index),
        set(splits.test_diseased.index),
        set(splits.suspect.index),
    ]
    total_union = set().union(*split_sets)
    assert len(total_union) == sum(len(s) for s in split_sets) == len(df)

    # Training split must contain exclusively confirmed healthy blood donors.
    assert set(splits.train_healthy["Category"].unique()) == {ad.HEALTHY_CATEGORY}
    # Suspect donors must remain isolated from training and confirmed disease sets.
    assert set(splits.suspect["Category"].unique()) == {ad.SUSPECT_CATEGORY}


def test_pipeline_fit_exclusively_on_healthy_training_data() -> None:
    df = ad.load_and_prepare_dataframe(DATA_PATH)
    splits = ad.split_dataset(df, random_state=42)

    pipeline = ad.build_pipeline(random_state=42)
    pipeline.fit(splits.train_healthy[ad.FEATURES])

    expected_medians = splits.train_healthy[ad.FEATURES].median().to_numpy()
    imputer_stats = pipeline.named_steps["imputer"].statistics_
    np.testing.assert_allclose(imputer_stats, expected_medians, rtol=1e-7, atol=1e-7)

    # Verify global dataset medians differ from healthy-train medians on at least one skewed marker.
    global_medians = df[ad.FEATURES].median().to_numpy()
    assert not np.allclose(imputer_stats, global_medians)

    # Verify mutating holdout test values does not affect fitted imputer/scaler/model.
    df_perturbed = df.copy()
    test_idx = splits.test_diseased.index
    df_perturbed.loc[test_idx, "ALT"] = 99999.0
    splits_p = ad.split_dataset(df_perturbed, random_state=42)
    pipeline_p = ad.build_pipeline(random_state=42)
    pipeline_p.fit(splits_p.train_healthy[ad.FEATURES])

    np.testing.assert_allclose(
        pipeline.named_steps["scaler"].mean_,
        pipeline_p.named_steps["scaler"].mean_,
    )
    np.testing.assert_allclose(
        pipeline.named_steps["scaler"].scale_,
        pipeline_p.named_steps["scaler"].scale_,
    )


def test_calibrated_threshold_produces_valid_bounded_metrics(tmp_path: Path) -> None:
    report = ad.run_pipeline(
        data_path=DATA_PATH,
        output_dir=tmp_path / "charts",
        random_state=42,
    )
    test_metrics = report["test_metrics"]
    val_metrics = report["validation_metrics"]

    assert val_metrics["threshold"] == test_metrics["threshold"]
    for key in ("roc_auc", "pr_auc", "precision", "recall", "f1", "fpr"):
        assert 0.0 <= test_metrics[key] <= 1.0

    cm = np.array(test_metrics["confusion_matrix"])
    assert cm.shape == (2, 2)
    assert cm.sum() == (
        test_metrics["support_normal"] + test_metrics["support_abnormal"]
    )
    assert test_metrics["roc_auc"] > 0.85


def test_ordered_label_counts_never_inverts_minus_one_and_one() -> None:
    # Case 1: Normal (1) outnumbers Anomaly (-1)
    majority_normal = pd.Series([1, 1, 1, -1])
    counts_1 = ad.ordered_label_counts(majority_normal)
    assert list(counts_1.index) == [-1, 1]
    assert int(counts_1.loc[-1]) == 1
    assert int(counts_1.loc[1]) == 3

    # Case 2: Anomaly (-1) outnumbers Normal (1)
    majority_anomaly = pd.Series([-1, -1, -1, 1])
    counts_2 = ad.ordered_label_counts(majority_anomaly)
    assert list(counts_2.index) == [-1, 1]
    assert int(counts_2.loc[-1]) == 3
    assert int(counts_2.loc[1]) == 1

    # Case 3: Missing one class still preserves [-1, 1] order with 0 fill
    only_normal = pd.Series([1, 1])
    counts_3 = ad.ordered_label_counts(only_normal)
    assert list(counts_3.index) == [-1, 1]
    assert int(counts_3.loc[-1]) == 0
    assert int(counts_3.loc[1]) == 2


def test_headless_chart_generation_creates_expected_pngs(tmp_path: Path) -> None:
    assert matplotlib.get_backend().lower() == "agg"

    out_dir = tmp_path / "images"
    report = ad.run_pipeline(
        data_path=DATA_PATH,
        output_dir=out_dir,
        random_state=42,
    )

    expected_files = {
        "anomaly_vs_normal_counts.png",
        "roc_pr_curves.png",
        "score_distribution_and_threshold.png",
    }
    created_names = {Path(p).name for p in report["charts"]}
    assert created_names == expected_files
    for name in expected_files:
        file_path = out_dir / name
        assert file_path.exists()
        assert file_path.stat().st_size > 5_000
