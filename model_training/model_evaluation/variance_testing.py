from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon


@dataclass
class VarianceRatioResult:
    """Per-feature variance ratio diagnostics across subjects."""

    feature_name: str
    n_subjects: int
    median_ratio: float
    mean_ratio: float
    ci_lower: float
    ci_upper: float
    wilcoxon_p: float
    significant: bool
    collapsed_subjects: int
    zero_true_variance_subjects: int
    error: Optional[str] = None


def _bootstrap_ci(
    log_ratios: np.ndarray,
    *,
    confidence: float = 0.95,
    n_bootstrap: int = 2000,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float]:
    """Return a percentile CI for the variance ratio (computed in log-space)."""
    if log_ratios.size == 0:
        return np.nan, np.nan
    generator = rng or np.random.default_rng()
    samples = generator.choice(log_ratios, size=(n_bootstrap, log_ratios.size), replace=True)
    medians = np.median(samples, axis=1)
    lower_q = (1.0 - confidence) / 2.0
    upper_q = 1.0 - lower_q
    lower, upper = np.quantile(medians, [lower_q, upper_q])
    return float(np.exp(lower)), float(np.exp(upper))


def compute_variance_ratio_results(
    true_sequences: Sequence[np.ndarray],
    pred_sequences: Sequence[np.ndarray],
    observation_cols: Sequence[str],
    *,
    min_visits: int = 3,
    alpha: float = 0.05,
    collapse_threshold: float = 0.5,
    random_state: int = 42,
) -> List[VarianceRatioResult]:
    """
    Compare per-feature variances between generated and true trajectories.

    The test is performed on subject-level variances (ddof=1) to avoid overweighting
    subjects with longer trajectories. Significance is assessed via a Wilcoxon
    signed-rank test on log variance ratios.
    """
    if not true_sequences or not pred_sequences:
        raise ValueError("true_sequences and pred_sequences must be non-empty for variance analysis.")
    if len(true_sequences) != len(pred_sequences):
        raise ValueError(
            f"true_sequences and pred_sequences differ in length: {len(true_sequences)} vs {len(pred_sequences)}."
        )
    if not observation_cols:
        raise ValueError("observation_cols is empty; cannot compute variance ratios.")

    feature_count = len(observation_cols)
    rng = np.random.default_rng(random_state)
    results: List[VarianceRatioResult] = []

    for seq_idx, (true_seq, pred_seq) in enumerate(zip(true_sequences, pred_sequences)):
        if true_seq.shape[1] != feature_count or pred_seq.shape[1] != feature_count:
            raise ValueError(
                f"Sequence {seq_idx} feature dimension mismatch. "
                f"Expected {feature_count} features but got true={true_seq.shape[1]}, pred={pred_seq.shape[1]}."
            )
        if true_seq.shape[0] != pred_seq.shape[0]:
            raise ValueError(
                f"Sequence {seq_idx} visit count mismatch between true ({true_seq.shape[0]}) and predicted "
                f"({pred_seq.shape[0]}). Ensure trajectories are aligned before variance analysis."
            )

    for feat_idx, feature_name in enumerate(observation_cols):
        ratios: List[float] = []
        collapsed_subjects = 0
        zero_true_variance_subjects = 0
        errors: List[str] = []

        for subj_idx, (true_seq, pred_seq) in enumerate(zip(true_sequences, pred_sequences)):
            if true_seq.shape[0] < min_visits:
                continue
            true_feature = true_seq[:, feat_idx]
            pred_feature = pred_seq[:, feat_idx]
            true_var = np.var(true_feature, ddof=1)
            pred_var = np.var(pred_feature, ddof=1)

            if not (np.isfinite(true_var) and np.isfinite(pred_var)):
                errors.append(f"Subject {subj_idx} produced non-finite variance for {feature_name}.")
                continue
            if np.isclose(true_var, 0.0, atol=1e-8):
                zero_true_variance_subjects += 1
                continue

            ratio = float(pred_var / true_var)
            ratios.append(ratio)
            if ratio < collapse_threshold:
                collapsed_subjects += 1

        if not ratios:
            results.append(
                VarianceRatioResult(
                    feature_name=feature_name,
                    n_subjects=0,
                    median_ratio=np.nan,
                    mean_ratio=np.nan,
                    ci_lower=np.nan,
                    ci_upper=np.nan,
                    wilcoxon_p=np.nan,
                    significant=False,
                    collapsed_subjects=collapsed_subjects,
                    zero_true_variance_subjects=zero_true_variance_subjects,
                    error="No valid subjects with non-zero true variance.",
                )
            )
            continue

        ratio_arr = np.asarray(ratios, dtype=float)
        log_ratios = np.log(ratio_arr)

        if ratio_arr.size < 2:
            wilcoxon_p = np.nan
            significant = False
        elif np.allclose(log_ratios, 0.0):
            wilcoxon_p = 1.0
            significant = False
        else:
            try:
                _, wilcoxon_p = wilcoxon(log_ratios, alternative="two-sided", zero_method="zsplit", correction=False)
                significant = np.isfinite(wilcoxon_p) and wilcoxon_p < alpha
            except ValueError as exc:
                wilcoxon_p = np.nan
                significant = False
                errors.append(f"Wilcoxon test failed for {feature_name}: {exc}")

        ci_lower, ci_upper = _bootstrap_ci(log_ratios, rng=rng)

        results.append(
            VarianceRatioResult(
                feature_name=feature_name,
                n_subjects=ratio_arr.size,
                median_ratio=float(np.median(ratio_arr)),
                mean_ratio=float(np.mean(ratio_arr)),
                ci_lower=ci_lower,
                ci_upper=ci_upper,
                wilcoxon_p=float(wilcoxon_p) if np.isfinite(wilcoxon_p) else np.nan,
                significant=significant,
                collapsed_subjects=collapsed_subjects,
                zero_true_variance_subjects=zero_true_variance_subjects,
                error="; ".join(errors) if errors else None,
            )
        )

    return results
