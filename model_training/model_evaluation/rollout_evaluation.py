import os
import sys
from importlib import import_module
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from trajectory_generation import SubjectTrajectoryResult, generate_subject_rollout
from trajectory_plotter import TrajectoryPlotter
from mantel_testing import MantelResult, compute_mantel_result, summarize_mantel_results
from mmd_testing import compute_multivariate_mmd, compute_per_feature_mmd, compute_long_range_mmd
from variance_testing import VarianceRatioResult, compute_variance_ratio_results

"""
Transformer-only rollout evaluation using schema-defined input/output ordering.

This script autoregressively rolls out trajectories by:
- Reconstructing model inputs at each step as [true actions_t, predicted state_t, time_delta_t->t+1]
- Using a decoder-only transformer with a causal mask
- Post-processing outputs by rounding ordinal continuous variables and enforcing
  one-hot constraints within categorical groups (argmax), plus thresholding
  independent binary columns at 0.5.
"""

# Ensure model_training and package root ('autoreg') are importable
_model_training_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_pkg_root_dir = os.path.abspath(os.path.join(_model_training_dir, '..'))
_current_dir = os.path.dirname(os.path.abspath(__file__))
for p in (_model_training_dir, _pkg_root_dir, _current_dir):
    if p not in sys.path:
        sys.path.insert(0, p)


from train_moe_transformer import build_model_from_schema
from preprocessing import ORDINAL_VARS
from utils import (
    load_schema,
    derive_feature_sets_from_schema,
    print_feature_sets,
    load_validation_data,
    load_and_inspect_scalers,
    validate_scaler_coverage,
    validate_train_val_alignment,
    build_category_indices,
)
HyppoMMD = None  # Populated after dependency validation.

def _require_dependency(import_path: str, pip_name: str) -> None:
    """Require an optional dependency needed for statistical tests.

    This script produces research-grade results; silently skipping statistical tests risks
    invalid conclusions. Fail fast with a clear installation hint.
    """
    try:
        import_module(import_path)
    except Exception as exc:
        raise ImportError(
            f"Missing required dependency for evaluation: '{import_path}'. "
            f"Install via `pip install {pip_name}` (or conda equivalent) and rerun."
        ) from exc


TITLE_FONTSIZE = 18
SUBTITLE_FONTSIZE = 16
AXIS_LABEL_FONTSIZE = 14
TICK_LABEL_FONTSIZE = 12
LEGEND_FONTSIZE = 12

FEATURE_DISPLAY_OVERRIDES = {
    'ADNI_MEM': 'ADNI Mem',
}

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

torch.manual_seed(24)
np.random.seed(24)

# Hyppo's MMD default is an unbiased estimator (bias=False) which can be negative for finite samples.
# Set to True if you prefer a non-negative biased (V-statistic) estimate for reporting.
MMD_BIAS = True
# Hyppo permutation tests can be parallelized; set to 1 for maximum determinism/debuggability.
MMD_WORKERS = 1

# Define key column names
SUBJECT_ID_COL = 'subject_id'
TIME_COL = 'months_since_bl'  # Absolute time column
# Relative time-gap feature used as model input; utils will alias to 'next_visit_months' if present
TIME_GAP_COL = 'time_delta'
ACTION_ABLATION = False

# Resolve all repo-relative resources from the script location to avoid CWD-dependent behavior.
EVAL_DIR = Path(__file__).resolve().parent
MODEL_TRAINING_DIR = EVAL_DIR.parent

# These statistical tests are required for paper-grade evaluation.
_require_dependency("hyppo.ksample", "hyppo")
_require_dependency("skbio.stats.distance", "scikit-bio")
HyppoMMD = import_module("hyppo.ksample").MMD

# Load the validation set and ensure unique chronological visits per subject
X_VAL_PATH = MODEL_TRAINING_DIR / "X_test.csv"
X_val_df, X_val_df_unique_visits = load_validation_data(X_VAL_PATH, SUBJECT_ID_COL, TIME_COL, TIME_GAP_COL)

SCHEMA_PATH = MODEL_TRAINING_DIR / "columns_schema.json"
schema = load_schema(SCHEMA_PATH)
model_input_cols, action_cols, observation_cols, state_cols = derive_feature_sets_from_schema(schema, TIME_GAP_COL)

# Determine the effective time-gap column name present in model_input_cols
EFFECTIVE_GAP_COL = (
    'next_visit_months' if 'next_visit_months' in model_input_cols else TIME_GAP_COL
)

# --- Print feature list orders for transparency (reflecting configuration) ---
print_feature_sets(model_input_cols, action_cols, observation_cols, state_cols)

# Define model input and target sizes based on the derived feature lists
model_input_size_derived = len(model_input_cols)
model_target_size_derived = len(observation_cols)

print(f"\n--- Derived Model Dimensions (based on configuration) ---")
print(f"Model input size: {model_input_size_derived}")
print(f"Model target size: {model_target_size_derived}")
print(f"--- End Derived Model Dimensions ---\n")

base_dir = str(MODEL_TRAINING_DIR)

preferred = os.path.join(base_dir, "best_moe_transformer_model.pt")
best_path = preferred if os.path.exists(preferred) else preferred

# Initialize the model
# Model parameters
d_model = 256
nhead = 4
num_layers = 3
dim_feedforward = 768
dropout = 0.3
num_experts = 8
num_experts_per_tok = 1

model, aux = build_model_from_schema(
    SCHEMA_PATH,
    d_model=d_model,
    nhead=nhead,
    num_layers=num_layers,
    dim_feedforward=dim_feedforward,
    dropout=dropout,
    num_experts=num_experts,
    num_experts_per_tok=num_experts_per_tok,
)

cont_idx = aux.get("cont_idx", [])    # indices of continuous/ordinal outputs within observation_cols
bin_idx = aux.get("bin_idx", [])      # indices of binary outputs within observation_cols
if os.path.exists(best_path):
    ckpt = torch.load(best_path, map_location=device)
    state_dict = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state_dict)
    print(f"Loaded Transformer from '{best_path}'")
else:
    raise FileNotFoundError(
        f"Best checkpoint not found at {best_path}. "
        "Rollout evaluation requires a trained checkpoint."
    )
model = model.to(device)
model.eval()

# Build categorical group indices for argmax enforcement and a set of independent binary cols.
# The schema-defined y_categorical_groups maps a group name (e.g., 'PTMARRY')
# to its one-hot columns (e.g., ['PTMARRY_Divorced', ...]). We enforce a valid
# one-hot by argmax within each group, and threshold the remaining binary columns at 0.5.
group_indices, group_member_indices = build_category_indices(schema, observation_cols)
independent_bin_indices = [i for i in bin_idx if i not in set(group_member_indices)]

# Load the scalers
scaler_X, scaler_y = load_and_inspect_scalers(
    MODEL_TRAINING_DIR / "scaler_X.joblib",
    MODEL_TRAINING_DIR / "scaler_y.joblib",
)

# --- Validate Scaler Feature Names and Coverage ---
validate_scaler_coverage(
    scaler_X,
    scaler_y,
    trajectory_cols=list(set(state_cols) | {TIME_COL, EFFECTIVE_GAP_COL}),
    observation_cols=observation_cols,
)

features_to_plot_requested = ['ABETA', 'Hippocampus']
PLOTTING_SUBJECT_LIMIT = 10 # Define a constant for how many subjects to plot
MIN_VISITS_FOR_EVAL = 6  # Minimum visits required to evaluate a subject
MAX_VISITS_FOR_VECTOR = 21  # Visits retained when vectorizing sequences for MMD
MANTEL_GROUP_PERMUTATIONS = 5000  # Permutations for cohort-level Mantel sanity check
MANTEL_GROUP_RANDOM_STATE = 42

subjects = X_val_df[SUBJECT_ID_COL].unique()

subject_results: List[SubjectTrajectoryResult] = []
subject_mantel_results: List[MantelResult] = []
subject_level_true_sequences: List[np.ndarray] = []
subject_level_pred_sequences: List[np.ndarray] = []
max_sequence_len_observed = 0
mantel_available = True

plotter = TrajectoryPlotter(
    features_to_plot_requested=features_to_plot_requested,
    state_cols=state_cols,
    time_col=TIME_COL,
    max_subject_plots=PLOTTING_SUBJECT_LIMIT,
    display_overrides=FEATURE_DISPLAY_OVERRIDES,
    scaler_X=scaler_X,
    scaler_y=scaler_y,
    title_fontsize=TITLE_FONTSIZE,
    subtitle_fontsize=SUBTITLE_FONTSIZE,
    axis_label_fontsize=AXIS_LABEL_FONTSIZE,
    tick_label_fontsize=TICK_LABEL_FONTSIZE,
    legend_fontsize=LEGEND_FONTSIZE,
)

# --- Critical Validation: Compare column orders between train and validation sets ---
print("Validating column order consistency between training and validation datasets...")
y_train_effective = validate_train_val_alignment(
    MODEL_TRAINING_DIR / "X_train.csv",
    MODEL_TRAINING_DIR / "y_train.csv",
    observation_cols,
    SUBJECT_ID_COL,
    model_input_cols,
)

subjects_total = int(X_val_df[SUBJECT_ID_COL].nunique())
subjects_skipped_min_visits = 0
subjects_failed_rollout = 0

for subject_idx, subject in enumerate(subjects):
    print(f"Processing subject: {subject} ({subject_idx + 1}/{len(subjects)})")
    # Use X_val_df_unique_visits to ensure a unique, chronological sequence of visits
    subject_true_data_df = X_val_df_unique_visits[X_val_df_unique_visits[SUBJECT_ID_COL] == subject].sort_values(by=TIME_COL).reset_index(drop=True)

    # Ablate the actions if ACTION_ABLATION is True
    if ACTION_ABLATION:
        print("WARNING: ABLATING ACTIONS - Please ensure this is expected behavior")
        # Set all actions in the dataframe to 0 for ablation study
        subject_true_data_df[action_cols] = 0

    num_visits = len(subject_true_data_df)
    if num_visits < MIN_VISITS_FOR_EVAL:
        print(f"Subject {subject} has fewer than {MIN_VISITS_FOR_EVAL} visits. Skipping.")
        subjects_skipped_min_visits += 1
        continue
    max_sequence_len_observed = max(max_sequence_len_observed, num_visits)

    try:
        trajectory_result = generate_subject_rollout(
            subject_id=subject,
            subject_true_df=subject_true_data_df,
            model=model,
            device=device,
            model_input_cols=model_input_cols,
            observation_cols=observation_cols,
            state_cols=state_cols,
            action_cols=action_cols,
            time_col=TIME_COL,
            effective_gap_col=EFFECTIVE_GAP_COL,
            fallback_gap_col=TIME_GAP_COL,
            cont_idx=cont_idx,
            bin_idx=bin_idx,
            group_indices=group_indices,
            independent_bin_indices=independent_bin_indices,
            ordinal_vars=ORDINAL_VARS,
            schema=schema,
            scaler_X=scaler_X,
            scaler_y=scaler_y,
        )
    except ValueError as exc:
        print(f"Warning: Failed to process subject {subject}: {exc}")
        subjects_failed_rollout += 1
        continue

    subject_results.append(trajectory_result)
    # Use consistently scaled targets for statistical tests to avoid mixed-unit artifacts
    # when inverse-scaling coverage is incomplete.
    subject_level_true_sequences.append(
        trajectory_result.true_scaled_df[observation_cols].to_numpy(dtype=float)
    )
    subject_level_pred_sequences.append(
        trajectory_result.predicted_scaled_df[observation_cols].to_numpy(dtype=float)
    )
    max_sequence_len_observed = max(max_sequence_len_observed, trajectory_result.timepoints)

    # --- Mantel test per subject on pairwise correlation structure across timepoints ---
    mantel_result: Optional[MantelResult] = None
    if mantel_available:
        try:
            mantel_result = compute_mantel_result(
                subject_id=subject,
                true_targets=subject_level_true_sequences[-1],
                pred_targets=subject_level_pred_sequences[-1],
            )
        except ImportError as exc:
            mantel_available = False
            print(f"Warning: Mantel test unavailable: {exc}")
        except ValueError as exc:
            print(f"Warning: Mantel test skipped for subject {subject}: {exc}")
        except Exception as exc:
            print(f"Warning: Mantel test failed for subject {subject}: {exc}")
    if mantel_result is None:
        mantel_result = MantelResult(
            subject_id=subject,
            timepoints=int(trajectory_result.timepoints),
            features=int(trajectory_result.num_features),
            mantel_r=np.nan,
            mantel_p=np.nan,
        )
    subject_mantel_results.append(mantel_result)

    plotter.plot_subject(subject_id=subject, trajectory_result=trajectory_result)
    
# After the loop, print a summary of plotting.
print(f"\nFinished iterating over {subjects_total} subjects.")
print(f"Subjects skipped (<{MIN_VISITS_FOR_EVAL} visits): {subjects_skipped_min_visits}")
print(f"Subjects failed rollout generation: {subjects_failed_rollout}")
print(f"Subjects successfully evaluated: {len(subject_results)}")
if plotter.plots_generated > 0:
    print(f"Plotting was shown for the first {plotter.plots_generated} subjects with available data.")
elif PLOTTING_SUBJECT_LIMIT > 0:
    print(f"No subjects were plotted (limit was {PLOTTING_SUBJECT_LIMIT}, but no suitable data or all subjects processed after limit was reached).")
else:
    print("Plotting was disabled (PLOTTING_SUBJECT_LIMIT = 0).")

# --- MMD Analysis Section (Per-Feature using Hyppo) ---
print("\n--- Per-Feature Maximum Mean Discrepancy (subject-level, Hyppo) ---")
if HyppoMMD is None:
    raise ImportError("Hyppo is required for MMD analysis; install via `pip install hyppo`.")
elif not subject_level_true_sequences or not subject_level_pred_sequences:
    print("No subject-level trajectories collected for MMD analysis. Skipping.")
else:
    if not MMD_BIAS:
        print(
            "Note: Hyppo MMD uses an unbiased MMD^2 estimator by default (bias=False); "
            "the reported statistic can be negative for finite samples. Interpret similarity primarily via p-values."
        )
    effective_max_visits = min(MAX_VISITS_FOR_VECTOR, max_sequence_len_observed)
    if effective_max_visits < MIN_VISITS_FOR_EVAL:
        print(f"Insufficient visit depth for subject-level MMD (max visits observed: {max_sequence_len_observed}).")
    else:
        print(f"Vectorizing subject trajectories using the first {effective_max_visits} visits (masking shorter sequences).")
        alpha = 0.05
        try:
            feature_results, significantly_different_uncorrected, significantly_different_corrected = compute_per_feature_mmd(
                true_sequences=subject_level_true_sequences,
                pred_sequences=subject_level_pred_sequences,
                observation_cols=observation_cols,
                effective_max_visits=effective_max_visits,
                hyppo_cls=HyppoMMD,
                alpha=alpha,
                bias=MMD_BIAS,
                workers=MMD_WORKERS,
            )
        except ValueError as exc:
            print(f"Per-feature MMD calculation failed: {exc}")
            feature_results = []
        else:
            for res in feature_results:
                print(f"  Calculating MMD for feature: {res.feature_name}...")
                if res.error:
                    print(f"    {res.error}")
                else:
                    print(
                        f"    {res.feature_name}: MMD Stat = {res.statistic:.4e}, "
                        f"P-value = {res.p_value:.4f}, P-value (Bonf.) = {res.corrected_p_value:.4f}"
                    )

        if feature_results:
            print("\nPer-Feature MMD Analysis Summary:")
            print(f"Total features analyzed: {len(feature_results)}")
            num_valid_results = sum(1 for res in feature_results if res.is_valid)
            print(f"Number of features with valid MMD results: {num_valid_results}")
            if num_valid_results > 0:
                print(f"Number of features significantly different (p < {alpha}, uncorrected): {significantly_different_uncorrected}")
                print(f"Number of features significantly different (p < {alpha}, Bonferroni corrected): {significantly_different_corrected}")
                if significantly_different_uncorrected == 0:
                    print("  -> STRONG SUCCESS: No features show distributional differences (even before correction).")
                elif significantly_different_corrected == 0:
                    print(
                        f"  -> MARGINAL SUCCESS: {significantly_different_uncorrected} features differ uncorrected, "
                        "but none after correction (differences may be noise)."
                    )
                else:
                    print(f"  -> WARNING: {significantly_different_corrected} features show significant distributional differences.")
            else:
                print("No valid MMD results to summarize significance for per-feature tests.")

# --- Multivariate MMD Analysis (Transition-based, Hyppo) ---
print("\n--- Multivariate MMD Analysis (Transition-based, Hyppo) ---")
if HyppoMMD is None:
    raise ImportError("Hyppo is required for MMD analysis; install via `pip install hyppo`.")
elif not subject_level_true_sequences or not subject_level_pred_sequences:
    print("No subject-level trajectories collected for multivariate MMD.")
else:
    # 1. Transition MMD (Local Consistency)
    print(f"1. Performing multivariate MMD on state transitions (s_t -> s_t+1)...")
    try:
        mv_result = compute_multivariate_mmd(
            true_sequences=subject_level_true_sequences,
            pred_sequences=subject_level_pred_sequences,
            hyppo_cls=HyppoMMD,
            bias=MMD_BIAS,
            workers=MMD_WORKERS,
        )
        print(f"   Transition MMD Results:")
        print(f"   Statistic: {mv_result.statistic:.4e}, P-value: {mv_result.p_value:.4f}")
        if mv_result.is_significant:
            print(f"   -> FAIL: Step-wise dynamics differ significantly (p < {mv_result.alpha}).")
        else:
            print(f"   -> PASS: Step-wise dynamics are indistinguishable (p >= {mv_result.alpha}).")
    except ValueError as exc:
        print(f"   Transition MMD skipped: {exc}")
    except Exception as exc:
        print(f"   Transition MMD failed: {exc}")

    # 2. Long-Range MMD (Global Consistency)
    print(f"\n2. Performing multivariate MMD on long-range dependency (s_start, s_end)...")
    try:
        lr_result = compute_long_range_mmd(
            true_sequences=subject_level_true_sequences,
            pred_sequences=subject_level_pred_sequences,
            hyppo_cls=HyppoMMD,
            bias=MMD_BIAS,
            workers=MMD_WORKERS,
        )
        print(f"   Long-Range MMD Results:")
        print(f"   Statistic: {lr_result.statistic:.4e}, P-value: {lr_result.p_value:.4f}")
        if lr_result.statistic < 0 and not MMD_BIAS:
            print(
                "   Note: Negative MMD statistic is expected with the unbiased estimator (bias=False). "
                "Set MMD_BIAS = True near the top of this script to report a non-negative biased statistic."
            )
        if lr_result.is_significant:
            print(f"   -> FAIL: Global trajectories drift significantly (p < {lr_result.alpha}).")
        else:
            print(f"   -> PASS: Global trajectories are indistinguishable (p >= {lr_result.alpha}).")
    except ValueError as exc:
        print(f"   Long-Range MMD skipped: {exc}")
    except Exception as exc:
        print(f"   Long-Range MMD failed: {exc}")

# --- Variance Ratio Test (Stochasticity Check) ---
print("\n--- Variance Ratio Test (Stochasticity Check) ---")
if not subject_level_true_sequences or not subject_level_pred_sequences:
    print("No data for variance test.")
else:
    try:
        variance_results = compute_variance_ratio_results(
            subject_level_true_sequences,
            subject_level_pred_sequences,
            observation_cols=observation_cols,
            min_visits=MIN_VISITS_FOR_EVAL,
            alpha=0.05,
        )
    except ValueError as exc:
        print(f"Variance ratio analysis failed: {exc}")
    else:
        valid_variance_results = [res for res in variance_results if res.n_subjects > 0]
        if not valid_variance_results:
            print("No valid variance ratios (all features constant or insufficient visits).")
        else:
            median_ratios = np.array([res.median_ratio for res in valid_variance_results], dtype=float)
            median_of_medians = float(np.nanmean(median_ratios))
            print(f"Median variance ratio across features (Generated / True): {median_of_medians:.4f}")
            print("  (1.0 = matched stochasticity; <1.0 = over-smoothing; >1.0 = injected noise)")

            significant_shifts = [
                res for res in valid_variance_results if res.significant and np.isfinite(res.wilcoxon_p)
            ]
            if significant_shifts:
                print("\nFeatures with significant variance shift (Wilcoxon p < 0.05):")
                for res in sorted(significant_shifts, key=lambda r: r.wilcoxon_p):
                    direction = "higher" if res.median_ratio > 1.0 else "lower"
                    print(
                        f"  - {res.feature_name}: median ratio={res.median_ratio:.3f} "
                        f"(CI {res.ci_lower:.3f}-{res.ci_upper:.3f}), "
                        f"p={res.wilcoxon_p:.4f} [{direction} variance]"
                    )
            else:
                print("\nNo features show statistically significant variance shifts (Wilcoxon p < 0.05).")

            collapsed_features = [res for res in valid_variance_results if res.median_ratio < 0.5]
            if collapsed_features:
                print("\nVariance collapse alerts (median ratio < 0.5):")
                for res in collapsed_features:
                    print(f"  - {res.feature_name}: median ratio={res.median_ratio:.3f} across {res.n_subjects} subjects")

            inflated_features = [res for res in valid_variance_results if res.median_ratio > 2.0]
            if inflated_features:
                print("\nVariance inflation alerts (median ratio > 2.0):")
                for res in inflated_features:
                    print(f"  - {res.feature_name}: median ratio={res.median_ratio:.3f} across {res.n_subjects} subjects")

            zero_var_flags = [res for res in variance_results if res.zero_true_variance_subjects > 0]
            if zero_var_flags:
                print("\nFeatures skipped for zero true variance in some subjects (ratios undefined):")
                for res in zero_var_flags:
                    print(
                        f"  - {res.feature_name}: zero-variance subjects={res.zero_true_variance_subjects}, "
                        f"usable subjects={res.n_subjects}."
                    )

            variance_errors = [res for res in variance_results if res.error]
            if variance_errors:
                print("\nWarnings during variance analysis:")
                for res in variance_errors:
                    print(f"  - {res.feature_name}: {res.error}")

# --- Mantel Test Group Summary ---
print("\n--- Mantel Test (pairwise timepoint correlation structure) ---")
mantel_output_path = Path(__file__).resolve().parent / 'mantel_results_rollout.csv'
summarize_mantel_results(
    subject_mantel_results,
    output_path=mantel_output_path,
    true_sequences=subject_level_true_sequences,
    pred_sequences=subject_level_pred_sequences,
    n_permutations=MANTEL_GROUP_PERMUTATIONS,
    random_state=MANTEL_GROUP_RANDOM_STATE,
)

if subject_results:
    rmse_values = np.array(
        [
            float(np.sqrt(np.mean((pred - true) ** 2)))
            for true, pred in zip(subject_level_true_sequences, subject_level_pred_sequences)
        ],
        dtype=float,
    )
    print("\nSubject-level trajectory RMSE summary (native model units across all target features):")
    print(f"  Subjects evaluated: {len(subject_results)}")
    print(f"  Mean RMSE: {rmse_values.mean():.4f}")
    print(f"  Median RMSE: {np.median(rmse_values):.4f}")
    print(f"  Min/Max RMSE: ({rmse_values.min():.4f}, {rmse_values.max():.4f})")
else:
    print("\nNo subject-level RMSE statistics available.")

print("\nScript execution finished.")
