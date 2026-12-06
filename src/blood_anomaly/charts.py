"""Headless English matplotlib visualizations for Nested CV benchmark, robustness, and XAI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DISPLAY_NAMES: dict[str, str] = {
    "pca_reconstruction": "PCA Recon.",
    "isolation_forest": "Isolation Forest",
    "one_class_svm": "One-Class SVM",
    "lof_novelty": "LOF (Novelty)",
    "nested_auto_unsupervised": "Nested Auto-Select",
    "logistic_regression": "Logistic Reg. (Sup.)",
    "random_forest": "Random Forest (Sup.)",
}


def generate_benchmark_charts(
    benchmark_report: dict[str, Any],
    global_xai: dict[str, Any],
    sample_explanation: dict[str, Any] | None,
    output_dir: str | Path,
) -> list[Path]:
    """Generate publication-quality headless English charts into output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    generated.append(_plot_model_comparison(benchmark_report, out_dir / "model_comparison.png"))
    generated.append(_plot_roc_pr_curves(benchmark_report, out_dir / "roc_pr_curves.png"))
    generated.append(
        _plot_confusion_and_subgroups(
            benchmark_report, out_dir / "confusion_matrix_and_subgroups.png"
        )
    )
    generated.append(_plot_threshold_tradeoff(benchmark_report, out_dir / "threshold_tradeoff.png"))
    generated.append(
        _plot_feature_analysis(global_xai, sample_explanation, out_dir / "feature_analysis.png")
    )
    generated.append(
        _plot_robustness_analysis(benchmark_report, out_dir / "robustness_analysis.png")
    )
    return generated


def _plot_model_comparison(report: dict[str, Any], out_path: Path) -> Path:
    unsup = report["unsupervised_models"]
    nested = report["nested_auto_unsupervised"]
    sup = report["supervised_reference_baselines"]

    keys_unsup = [*unsup.keys(), "nested_auto_unsupervised"]
    keys_sup = list(sup.keys())
    all_keys = [*keys_unsup, *keys_sup]

    def _get_m(k: str) -> dict[str, Any]:
        if k == "nested_auto_unsupervised":
            return nested["metrics"]
        if k in unsup:
            return unsup[k]["metrics"]
        return sup[k]["metrics"]

    labels = [DISPLAY_NAMES.get(k, k) for k in all_keys]
    roc_means = [_get_m(k)["roc_auc"]["mean"] for k in all_keys]
    roc_err_lo = [max(0.0, _get_m(k)["roc_auc"]["mean"] - _get_m(k)["roc_auc"]["ci_low"]) for k in all_keys]
    roc_err_hi = [max(0.0, _get_m(k)["roc_auc"]["ci_high"] - _get_m(k)["roc_auc"]["mean"]) for k in all_keys]

    pr_means = [_get_m(k)["pr_auc"]["mean"] for k in all_keys]
    pr_err_lo = [max(0.0, _get_m(k)["pr_auc"]["mean"] - _get_m(k)["pr_auc"]["ci_low"]) for k in all_keys]
    pr_err_hi = [max(0.0, _get_m(k)["pr_auc"]["ci_high"] - _get_m(k)["pr_auc"]["mean"]) for k in all_keys]

    x = np.arange(len(all_keys))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=200)
    ax.bar(
        x - width / 2,
        roc_means,
        width,
        yerr=[roc_err_lo, roc_err_hi],
        capsize=4,
        color="#1f77b4",
        edgecolor="#1b263b",
        linewidth=0.6,
        label="ROC-AUC (95% Nadeau-Bengio CI)",
    )
    ax.bar(
        x + width / 2,
        pr_means,
        width,
        yerr=[pr_err_lo, pr_err_hi],
        capsize=4,
        color="#2ca02c",
        edgecolor="#1b4332",
        linewidth=0.6,
        label="PR-AUC (95% Nadeau-Bengio CI)",
    )

    sep_x = len(keys_unsup) - 0.5
    ax.axvline(sep_x, color="#444444", linestyle="--", linewidth=1.4)
    ax.axvspan(sep_x, len(all_keys) - 0.35, color="#f0f0f0", alpha=0.55, zorder=0)
    ax.text(
        (len(keys_unsup) - 1) / 2,
        1.075,
        "Unsupervised / Novelty Detection (Healthy-Only Fit)",
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color="#1d3557",
    )
    ax.text(
        len(keys_unsup) + (len(keys_sup) - 1) / 2,
        1.075,
        "Supervised Reference\n(Trained on Disease Labels)",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color="#555555",
    )

    for idx, (r, r_hi, p, p_hi) in enumerate(zip(roc_means, roc_err_hi, pr_means, pr_err_hi)):
        ax.text(idx - width / 2, min(r + r_hi + 0.008, 1.005), f"{r:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(idx + width / 2, min(p + p_hi + 0.008, 1.005), f"{p:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0.45, 1.13)
    ax.set_ylabel("Score (Repeated Stratified Nested 5x3 CV)")
    ax.set_title("Model Benchmark: Unsupervised Novelty Detectors vs. Supervised Reference Baselines", fontsize=11.5, pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _plot_roc_pr_curves(report: dict[str, Any], out_path: Path) -> Path:
    selected_name = report["selected_unsupervised_model"]["model_name"]
    unsup = report["unsupervised_models"]
    palette = {
        "pca_reconstruction": "#ff7f0e",
        "isolation_forest": "#1f77b4",
        "one_class_svm": "#9467bd",
        "lof_novelty": "#2ca02c",
    }

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=200)

    for name, info in unsup.items():
        curves = info["curves"]
        grid = np.asarray(curves["grid"])
        tpr_m = np.asarray(curves["roc_tpr_mean"])
        tpr_s = np.asarray(curves["roc_tpr_std"])
        pr_m = np.asarray(curves["pr_prec_mean"])
        pr_s = np.asarray(curves["pr_prec_std"])
        color = palette.get(name, "#333333")
        lw = 2.4 if name == selected_name else 1.5
        alpha = 1.0 if name == selected_name else 0.78
        roc_auc = info["metrics"]["roc_auc"]["mean"]
        pr_auc = info["metrics"]["pr_auc"]["mean"]
        tag = " [Selected]" if name == selected_name else ""

        ax_roc.plot(grid, tpr_m, color=color, lw=lw, alpha=alpha, label=f"{DISPLAY_NAMES.get(name, name)}{tag} ({roc_auc:.3f})")
        ax_pr.plot(grid, pr_m, color=color, lw=lw, alpha=alpha, label=f"{DISPLAY_NAMES.get(name, name)}{tag} ({pr_auc:.3f})")
        if name == selected_name:
            ax_roc.fill_between(grid, np.clip(tpr_m - tpr_s, 0, 1), np.clip(tpr_m + tpr_s, 0, 1), color=color, alpha=0.14)
            ax_pr.fill_between(grid, np.clip(pr_m - pr_s, 0, 1), np.clip(pr_m + pr_s, 0, 1), color=color, alpha=0.14)

    ax_roc.plot([0, 1], [0, 1], color="#7f7f7f", lw=1.1, linestyle="--", label="Random (0.500)")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.set_title("Mean Outer-Fold ROC Curves (Nested 5x3 CV)")
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.04)
    ax_roc.grid(True, linestyle="--", alpha=0.45)
    ax_roc.legend(loc="lower right", fontsize=8)

    cm_arr = np.asarray(report["selected_unsupervised_model"]["unique_patient_oof_confusion_matrix"], dtype=float)
    total_oof = float(cm_arr.sum())
    prevalence = float(cm_arr[1].sum() / total_oof) if total_oof > 0 else 0.0
    ax_pr.axhline(prevalence, color="#7f7f7f", lw=1.1, linestyle="--", label=f"Prevalence ({prevalence:.3f})")
    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision (PPV)")
    ax_pr.set_title("Mean Outer-Fold Precision-Recall Curves (Nested 5x3 CV)")
    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(-0.02, 1.05)
    ax_pr.grid(True, linestyle="--", alpha=0.45)
    ax_pr.legend(loc="lower left", fontsize=8)

    fig.suptitle("Unsupervised Novelty Detection: Outer-Fold Discrimination (Shaded = ±1 SD on Selected)", fontsize=11.5, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_confusion_and_subgroups(report: dict[str, Any], out_path: Path) -> Path:
    cm = np.asarray(report["selected_unsupervised_model"]["unique_patient_oof_confusion_matrix"], dtype=int)
    sel_name = DISPLAY_NAMES.get(report["selected_unsupervised_model"]["model_name"], "Selected")
    subgroups = report["subgroup_analysis"]

    fig, (ax_cm, ax_sub) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)

    im = ax_cm.imshow(cm, cmap="Blues", aspect="auto")
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Predicted Normal", "Predicted Anomaly"])
    ax_cm.set_yticklabels(["True Healthy", "True Confirmed Disease"])
    ax_cm.set_title(f"{sel_name}: Unique-Patient OOF Confusion Matrix (n={cm.sum()})")
    labels = [["TN", "FP"], ["FN", "TP"]]
    max_v = max(cm.max(), 1)
    for r in range(2):
        for c in range(2):
            val = cm[r, c]
            text_color = "white" if val > max_v * 0.55 else "#111111"
            ax_cm.text(c, r, f"{labels[r][c]}\n{val}", ha="center", va="center", color=text_color, fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    # Subgroup Recall with Wilson 95% CIs
    sub_labels: list[str] = []
    rec_vals: list[float] = []
    err_lo: list[float] = []
    err_hi: list[float] = []
    colors: list[str] = []

    for sex_k, info in subgroups["by_sex"].items():
        if info["recall"] is not None:
            warn = "*" if info["low_sample_warning"] else ""
            sub_labels.append(f"Sex: {sex_k} (n+={info['n_diseased']}){warn}")
            rec_vals.append(info["recall"])
            err_lo.append(max(0.0, info["recall"] - info["recall_wilson_95ci"][0]))
            err_hi.append(max(0.0, info["recall_wilson_95ci"][1] - info["recall"]))
            colors.append("#1f77b4")

    for age_k, info in subgroups["by_age_group"].items():
        if info["recall"] is not None:
            warn = "*" if info["low_sample_warning"] else ""
            sub_labels.append(f"Age {age_k} (n+={info['n_diseased']}){warn}")
            rec_vals.append(info["recall"])
            err_lo.append(max(0.0, info["recall"] - info["recall_wilson_95ci"][0]))
            err_hi.append(max(0.0, info["recall_wilson_95ci"][1] - info["recall"]))
            colors.append("#2ca02c")

    for stage_k, info in subgroups["by_disease_stage"].items():
        if info["recall"] is not None:
            warn = "*" if info["low_sample_warning"] else ""
            sub_labels.append(f"{stage_k} (n={info['n_cases']}){warn}")
            rec_vals.append(info["recall"])
            err_lo.append(max(0.0, info["recall"] - info["recall_wilson_95ci"][0]))
            err_hi.append(max(0.0, info["recall_wilson_95ci"][1] - info["recall"]))
            colors.append("#d62728")

    y_pos = np.arange(len(sub_labels))
    ax_sub.barh(
        y_pos,
        rec_vals,
        xerr=[err_lo, err_hi],
        capsize=3.5,
        color=colors,
        alpha=0.82,
        edgecolor="#222222",
        linewidth=0.5,
    )
    ax_sub.set_yticks(y_pos)
    ax_sub.set_yticklabels(sub_labels, fontsize=8.5)
    ax_sub.invert_yaxis()
    ax_sub.set_xlim(0.0, 1.08)
    ax_sub.set_xlabel("Recall (95% Wilson CI; * = n_diseased < 30)")
    ax_sub.set_title("Subgroup Detection Recall (Unique Patients)")
    ax_sub.grid(axis="x", linestyle="--", alpha=0.45)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _plot_threshold_tradeoff(report: dict[str, Any], out_path: Path) -> Path:
    td = report["threshold_tradeoff"]
    shifts = np.asarray(td["margin_shift"], dtype=float)

    fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=200)
    ax.plot(shifts, td["precision"], lw=2.0, color="#1f77b4", label="Precision")
    ax.plot(shifts, td["recall"], lw=2.0, color="#2ca02c", label="Recall (Sensitivity)")
    ax.plot(shifts, td["f1"], lw=2.3, color="#ff7f0e", label="F1-Score")
    ax.plot(shifts, td["specificity"], lw=1.8, linestyle="-.", color="#9467bd", label="Specificity")
    ax.plot(shifts, td["fpr"], lw=1.8, linestyle="--", color="#d62728", label="False Positive Rate (FPR)")
    ax.axvline(0.0, color="#111111", linestyle=":", linewidth=2.0, label="Inner-Calibrated Operating Point (Shift = 0)")

    ax.set_xlabel("Threshold Shift Relative to Inner-Calibrated Operating Point (Score Margin)")
    ax.set_ylabel("Metric Value")
    ax.set_title("Operating-Point Sensitivity Trade-Off Across Calibrated Score Margin")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="center right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _plot_feature_analysis(
    global_xai: dict[str, Any],
    sample_explanation: dict[str, Any] | None,
    out_path: Path,
) -> Path:
    ranked = global_xai["features_ranked"]
    feats = [r["feature"] for r in ranked]
    pr_means = [r["pr_auc_drop_mean"] for r in ranked]
    pr_stds = [r["pr_auc_drop_std"] for r in ranked]

    ncols = 2 if sample_explanation is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(12.0 if ncols == 2 else 7.2, 4.8), dpi=200)
    ax_glob = axes[0] if ncols == 2 else axes

    y_pos = np.arange(len(feats))
    ax_glob.barh(y_pos, pr_means, xerr=pr_stds, capsize=3, color="#1f77b4", alpha=0.85, edgecolor="#1b263b", linewidth=0.5)
    ax_glob.axvline(0.0, color="#222222", linewidth=0.9)
    ax_glob.set_yticks(y_pos)
    ax_glob.set_yticklabels(feats, fontsize=9)
    ax_glob.invert_yaxis()
    ax_glob.set_xlabel("Mean Outer-Test PR-AUC Drop Upon Permutation (±1 SD)")
    ax_glob.set_title("Global Model Sensitivity (Permutation Importance)")
    ax_glob.grid(axis="x", linestyle="--", alpha=0.45)

    if sample_explanation is not None:
        ax_loc = axes[1]
        contribs = sample_explanation["all_contributions"][:8]
        l_feats = [c["feature"] for c in contribs]
        l_deltas = [c["lofo_score_delta"] for c in contribs]
        bar_colors = ["#d62728" if d > 0 else "#2ca02c" for d in l_deltas]
        ly = np.arange(len(l_feats))
        ax_loc.barh(ly, l_deltas, color=bar_colors, alpha=0.85, edgecolor="#222222", linewidth=0.5)
        ax_loc.axvline(0.0, color="#222222", linewidth=0.9)
        ax_loc.set_yticks(ly)
        ax_loc.set_yticklabels(l_feats, fontsize=9)
        ax_loc.invert_yaxis()
        ax_loc.set_xlabel("LOFO Anomaly Score Delta (Positive = Pushes Toward Anomaly)")
        ax_loc.set_title("Local Technical Attribution (Synthetic Demo Sample)")
        ax_loc.grid(axis="x", linestyle="--", alpha=0.45)

    fig.suptitle(
        "Technical Feature-Level Model Analysis (Mathematical Sensitivity Only — Non-Diagnostic)",
        fontsize=11,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_robustness_analysis(report: dict[str, Any], out_path: Path) -> Path:
    rob = report["robustness"]
    miss = rob["synthetic_missingness_sensitivity"]
    noise = rob["gaussian_noise_sensitivity"]
    seeds = rob["seed_sensitivity"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=200)

    m_rates = [r["synthetic_mcar_rate"] * 100.0 for r in miss]
    ax1.plot(m_rates, [r["roc_auc"] for r in miss], marker="o", lw=2, label="ROC-AUC")
    ax1.plot(m_rates, [r["pr_auc"] for r in miss], marker="s", lw=2, label="PR-AUC")
    ax1.plot(m_rates, [r["f1"] for r in miss], marker="^", lw=2, label="F1")
    ax1.set_xlabel("Synthetic MCAR Missingness (%)")
    ax1.set_ylabel("5-Fold CV Mean")
    ax1.set_title("Sensitivity to Missing Data")
    ax1.set_ylim(0.5, 1.02)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="lower left", fontsize=8)

    n_sigmas = [r["noise_sigma_std_units"] for r in noise]
    ax2.plot(n_sigmas, [r["roc_auc"] for r in noise], marker="o", lw=2, label="ROC-AUC")
    ax2.plot(n_sigmas, [r["pr_auc"] for r in noise], marker="s", lw=2, label="PR-AUC")
    ax2.plot(n_sigmas, [r["f1"] for r in noise], marker="^", lw=2, label="F1")
    ax2.set_xlabel("Gaussian Noise σ (Healthy Std Units)")
    ax2.set_ylabel("5-Fold CV Mean")
    ax2.set_title("Sensitivity to Noisy Inputs")
    ax2.set_ylim(0.5, 1.02)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="lower left", fontsize=8)

    s_labels = [str(r["seed"]) for r in seeds]
    sx = np.arange(len(s_labels))
    ax3.bar(sx - 0.18, [r["roc_auc_mean"] for r in seeds], width=0.35, color="#1f77b4", label="ROC-AUC")
    ax3.bar(sx + 0.18, [r["pr_auc_mean"] for r in seeds], width=0.35, color="#2ca02c", label="PR-AUC")
    ax3.set_xticks(sx)
    ax3.set_xticklabels(s_labels)
    ax3.set_xlabel("Random Seed")
    ax3.set_ylabel("5-Fold CV Mean")
    ax3.set_title("Multi-Seed Stability")
    ax3.set_ylim(0.5, 1.02)
    ax3.grid(axis="y", linestyle="--", alpha=0.45)
    ax3.legend(loc="lower right", fontsize=8)

    fig.suptitle(
        f"Robustness Suite ({DISPLAY_NAMES.get(rob['evaluated_model'], rob['evaluated_model'])})",
        fontsize=11.5,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path
