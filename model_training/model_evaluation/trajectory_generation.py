from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from utils import (
    autoregressive_rollout_for_subject,
    inverse_scale_columns_inplace,
)


@dataclass
class SubjectTrajectoryResult:
    """Container for scaled/unscaled trajectories and summary statistics."""

    subject_id: str
    true_scaled_df: pd.DataFrame
    predicted_scaled_df: pd.DataFrame
    true_unscaled_df: pd.DataFrame
    predicted_unscaled_df: pd.DataFrame
    true_targets_unscaled: np.ndarray
    pred_targets_unscaled: np.ndarray
    timepoints: int
    num_features: int
    rmse_all_features: float


def _extract_time_gaps(
    subject_df: pd.DataFrame,
    time_col: str,
    effective_gap_col: str,
    fallback_gap_col: str,
) -> np.ndarray:
    """
    Derive the time-gap column used during scaling.

    Prefers `effective_gap_col` if present, otherwise falls back to `fallback_gap_col`
    and fails fast if neither is present.
    """
    if effective_gap_col in subject_df.columns:
        return subject_df[effective_gap_col].to_numpy()
    if fallback_gap_col in subject_df.columns:
        return subject_df[fallback_gap_col].to_numpy()
    raise ValueError(
        "Missing required time-gap feature for rollout evaluation. "
        f"Expected '{effective_gap_col}' (preferred) or '{fallback_gap_col}' in the subject dataframe. "
        "This codebase assumes preprocessing always emits 'next_visit_months'; "
        "regenerate data via preprocessing rather than deriving gaps from the time column."
    )


def _log(message: str, verbose: bool) -> None:
    """Guarded print helper."""
    if verbose:
        print(message)


def generate_subject_rollout(
    subject_id: str,
    subject_true_df: pd.DataFrame,
    model: torch.nn.Module,
    device: torch.device,
    model_input_cols: Sequence[str],
    observation_cols: Sequence[str],
    state_cols: Sequence[str],
    action_cols: Sequence[str],
    time_col: str,
    effective_gap_col: str,
    fallback_gap_col: str,
    cont_idx: Sequence[int],
    bin_idx: Sequence[int],
    group_indices: Dict[str, Sequence[int]],
    independent_bin_indices: Sequence[int],
    ordinal_vars: Sequence[str],
    schema: Dict,
    scaler_X: Optional[StandardScaler],
    scaler_y: Optional[StandardScaler],
    verbose: bool = True,
) -> SubjectTrajectoryResult:
    """
    Roll out a subject autoregressively and inverse-scale results for analysis.

    Returns a SubjectTrajectoryResult containing the scaled/unscaled trajectories,
    per-subject RMSE, and numpy arrays ready for downstream statistical tests.
    """
    predicted_states = autoregressive_rollout_for_subject(
        subject_true_df=subject_true_df,
        model=model,
        device=device,
        model_input_cols=model_input_cols,
        observation_cols=observation_cols,
        state_cols=state_cols,
        action_cols=action_cols,
        time_col=time_col,
        time_delta_col=effective_gap_col,
        cont_idx=cont_idx,
        bin_idx=bin_idx,
        group_indices=group_indices,
        independent_bin_indices=independent_bin_indices,
        ordinal_vars=ordinal_vars,
        schema=schema,
        scaler_X=scaler_X,
    )

    predicted_df = pd.DataFrame(predicted_states)
    desired_cols = list(dict.fromkeys(list(state_cols) + [time_col]))
    missing_cols = [col for col in desired_cols if col not in predicted_df.columns]
    if missing_cols:
        raise ValueError(
            f"Predicted trajectory for subject {subject_id} is missing columns: {missing_cols}"
        )
    predicted_df = predicted_df[desired_cols]

    gap_values = _extract_time_gaps(subject_true_df, time_col, effective_gap_col, fallback_gap_col)
    predicted_df[effective_gap_col] = gap_values
    if scaler_X is not None and hasattr(scaler_X, "feature_names_in_"):
        alt_name = "time_delta" if effective_gap_col == "next_visit_months" else "next_visit_months"
        if alt_name in scaler_X.feature_names_in_:
            predicted_df[alt_name] = gap_values

    true_scaled_df = subject_true_df.reset_index(drop=True).copy()
    pred_scaled_df = predicted_df.reset_index(drop=True).copy()
    true_unscaled_df = true_scaled_df.copy()
    pred_unscaled_df = pred_scaled_df.copy()

    if scaler_X is not None:
        _log("--- Unscaling True Trajectory (using scaler_X, per-column) ---", verbose)
        if hasattr(scaler_X, "feature_names_in_"):
            scaler_X_known = list(scaler_X.feature_names_in_)
            cols_to_unscale = [col for col in scaler_X_known if col in true_unscaled_df.columns]
            if cols_to_unscale:
                inverse_scale_columns_inplace(true_unscaled_df, cols_to_unscale, scaler_X, "scaler_X")
                _log(
                    f"Unscaled {len(cols_to_unscale)} columns in true trajectory using scaler_X (per-column).",
                    verbose,
                )
        else:
            raise ValueError("scaler_X loaded but 'feature_names_in_' attribute is missing. Cannot reliably unscale true trajectory.")

    if scaler_y is not None and scaler_X is not None:
        _log(
            "\n--- Unscaling Predicted Trajectory (scaler_y for targets, scaler_X for actions; per-column) ---",
            verbose,
        )
        if hasattr(scaler_y, "feature_names_in_"):
            scaler_y_known = list(scaler_y.feature_names_in_)
            pred_y_cols = [
                col for col in observation_cols if col in scaler_y_known and col in pred_unscaled_df.columns
            ]
            if pred_y_cols:
                inverse_scale_columns_inplace(pred_unscaled_df, pred_y_cols, scaler_y, "scaler_y")
                _log(
                    f"Unscaled {len(pred_y_cols)} target columns in predicted trajectory using scaler_y (per-column).",
                    verbose,
                )
        else:
            raise ValueError("scaler_y loaded but 'feature_names_in_' attribute is missing. Cannot reliably unscale predicted trajectory targets.")

        if hasattr(scaler_X, "feature_names_in_"):
            scaler_X_known = set(scaler_X.feature_names_in_)
            scaler_y_known = set(scaler_y.feature_names_in_)
            fallback_cols = [
                col
                for col in observation_cols
                if col not in scaler_y_known and col in scaler_X_known and col in pred_unscaled_df.columns
            ]
            if fallback_cols:
                inverse_scale_columns_inplace(
                    pred_unscaled_df,
                    fallback_cols,
                    scaler_X,
                    "scaler_X (fallback for targets)",
                )
                _log(
                    f"Unscaled {len(fallback_cols)} additional target columns using scaler_X as a fallback.",
                    verbose,
                )
        else:
            _log(
                "Warning: scaler_X loaded but 'feature_names_in_' attribute is missing. "
                "Cannot apply fallback unscale for targets.",
                verbose,
            )
    elif scaler_y is None:
        _log("Warning: scaler_y not provided; predicted targets remain in scaled units.", verbose)
    elif scaler_X is None:
        _log("Warning: scaler_X not provided; cannot unscale predicted targets/actions.", verbose)

    # Unscale time-related columns in the predicted trajectory using scaler_X.
    # These columns are copied from the (scaled) validation dataframe, so without this step
    # they remain in standardized units and will look "too low" in the Original Units plots.
    if scaler_X is not None:
        if hasattr(scaler_X, "feature_names_in_"):
            scaler_X_known = list(scaler_X.feature_names_in_)
            time_like_cols = [time_col, effective_gap_col]
            # If we materialized an alternate gap alias column, try unscaling it too.
            alt_gap = "time_delta" if effective_gap_col == "next_visit_months" else "next_visit_months"
            if alt_gap in pred_unscaled_df.columns:
                time_like_cols.append(alt_gap)
            cols_to_unscale_pred = [
                col for col in time_like_cols if col in scaler_X_known and col in pred_unscaled_df.columns
            ]
            if cols_to_unscale_pred:
                inverse_scale_columns_inplace(
                    pred_unscaled_df,
                    cols_to_unscale_pred,
                    scaler_X,
                    "scaler_X (time columns)",
                )
                _log(
                    f"Unscaled {len(cols_to_unscale_pred)} time columns in predicted trajectory using scaler_X.",
                    verbose,
                )
        else:
            raise ValueError(
                "scaler_X loaded but 'feature_names_in_' attribute is missing. "
                "Cannot reliably unscale predicted trajectory time columns."
            )

    if scaler_X is not None:
        if hasattr(scaler_X, "feature_names_in_"):
            scaler_X_known = list(scaler_X.feature_names_in_)
            action_cols_to_unscale = [col for col in action_cols if col in scaler_X_known and col in pred_unscaled_df.columns]
            if action_cols_to_unscale:
                inverse_scale_columns_inplace(
                    pred_unscaled_df,
                    action_cols_to_unscale,
                    scaler_X,
                    "scaler_X (actions)",
                )
                _log(
                    f"Unscaled {len(action_cols_to_unscale)} action columns in predicted trajectory using scaler_X.",
                    verbose,
                )
        else:
            raise ValueError(
                "scaler_X loaded but 'feature_names_in_' attribute is missing. "
                "Cannot reliably unscale predicted trajectory actions."
            )

    timepoints = len(subject_true_df)
    if not observation_cols:
        raise ValueError("Observation columns list is empty; cannot evaluate trajectories.")
    missing_true = [col for col in observation_cols if col not in true_unscaled_df.columns]
    missing_pred = [col for col in observation_cols if col not in pred_unscaled_df.columns]
    if missing_true:
        raise ValueError(f"True trajectory missing required observation columns: {missing_true}")
    if missing_pred:
        raise ValueError(f"Predicted trajectory missing required observation columns: {missing_pred}")

    true_targets = true_unscaled_df[observation_cols].to_numpy()
    pred_targets = pred_unscaled_df[observation_cols].to_numpy()
    if true_targets.shape != pred_targets.shape:
        raise ValueError(
            f"True/predicted observation shapes mismatch for subject {subject_id}: "
            f"{true_targets.shape} vs {pred_targets.shape}"
        )
    rmse = float(np.sqrt(np.mean((pred_targets - true_targets) ** 2)))

    if scaler_X is None or scaler_y is None:
        _log("Scalers not loaded. Plotting with original (potentially scaled) values.", verbose)

    return SubjectTrajectoryResult(
        subject_id=subject_id,
        true_scaled_df=true_scaled_df,
        predicted_scaled_df=pred_scaled_df,
        true_unscaled_df=true_unscaled_df,
        predicted_unscaled_df=pred_unscaled_df,
        true_targets_unscaled=true_targets,
        pred_targets_unscaled=pred_targets,
        timepoints=timepoints,
        num_features=true_targets.shape[1],
        rmse_all_features=rmse,
    )
