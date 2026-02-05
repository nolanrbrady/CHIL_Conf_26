from typing import List, Tuple
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.ensemble import ExtraTreesRegressor

# Fit on Train only

def _prepare_imputation_matrix(df, continuous_vars, ordinal_vars, categorical_vars_for_imputation_model, drop_vars):
    """
    Create the design matrix used by the imputer with forecasting-safe subject features and OHE categoricals.

    Forecasting-safe means that per-row subject summary features are computed using only information
    available at or before that row in the subject trajectory (based on temporal ordering).

    Returns:
        (df_for_imputation, temp_feature_names)
    """
    # Work on a copy to avoid mutating caller unexpectedly
    df = df.copy()

    # Drop variables NOT needed for imputation or as predictors (keep categoricals for OHE)
    vars_to_drop_immediately = [
        v for v in drop_vars if v not in categorical_vars_for_imputation_model
    ]
    df.drop(columns=vars_to_drop_immediately, inplace=True, errors='ignore')

    # Coerce numeric types for continuous & ordinal targets
    for col in continuous_vars + ordinal_vars:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # --- Forecasting-safe subject-history features (no future leakage) ---
    # These features are computed from prior visits only (per subject) and provide the imputer with
    # within-subject context without using any information from later visits.
    vars_for_subject_history = continuous_vars + ordinal_vars
    subject_history_features_list: list[str] = []
    if "subject_id" in df.columns:
        if "months_since_bl" in df.columns:
            sort_cols = ["subject_id", "months_since_bl"]
        elif "visit" in df.columns:
            sort_cols = ["subject_id", "visit"]
        else:
            # Fall back to the existing row order when no explicit time variable is present.
            # This keeps the function usable for unit tests or tables without temporal fields.
            sort_cols = ["subject_id"]

        df_sorted = df.sort_values(sort_cols, kind="mergesort")
        
        # Collect new features in a dictionary first to avoid fragmentation
        new_features = {}
        for col in vars_for_subject_history:
            if col not in df.columns:
                continue

            grouped = df_sorted.groupby("subject_id")[col]
            prev = grouped.shift(1)

            # Cumulative mean of prior observed values, ignoring missing values.
            # This is computed with running sum / count for speed and determinism.
            prev_sum = prev.fillna(0.0).groupby(df_sorted["subject_id"]).cumsum()
            prev_count = prev.notna().groupby(df_sorted["subject_id"]).cumsum()
            cummean = prev_sum / prev_count.replace(0, float("nan"))

            prev_feature_name = f"{col}_prev"
            cummean_feature_name = f"{col}_cummean"
            
            # Use index alignment to ensure correct assignment
            new_features[prev_feature_name] = prev.reindex(df.index)
            new_features[cummean_feature_name] = cummean.reindex(df.index)
            
            subject_history_features_list.extend([prev_feature_name, cummean_feature_name])
            
        # Bulk add all new features at once
        if new_features:
            df = pd.concat([df, pd.DataFrame(new_features)], axis=1)

    # Select columns for imputation matrix
    cols_to_select_for_imputation = (
        continuous_vars + ordinal_vars + subject_history_features_list + categorical_vars_for_imputation_model
    )
    cols_to_select_for_imputation = [c for c in cols_to_select_for_imputation if c in df.columns]

    df_for_imputation = df[cols_to_select_for_imputation].copy()

    # One-hot encode categoricals used as predictors (do not create dummy_na to avoid leakage via NA flags)
    if categorical_vars_for_imputation_model:
        df_for_imputation = pd.get_dummies(
            df_for_imputation,
            columns=[c for c in categorical_vars_for_imputation_model if c in df_for_imputation.columns],
            prefix=[c for c in categorical_vars_for_imputation_model if c in df_for_imputation.columns],
            dummy_na=False,
        )

    return df_for_imputation, subject_history_features_list


def train_mice_imputer(df_train,
                        continuous_vars,
                        ordinal_vars,
                        categorical_vars_for_imputation_model,
                        drop_vars,
                        *,
                        n_estimators: int = 150,
                        max_iter: int = 50,
                        tol: float = 1e-3,
                        random_state: int = 0,
                        n_jobs: int = -1,
                        verbose: int = 2):
    """Fit the IterativeImputer **only** on the training split and return the fitted imputer
    along with the exact training column schema used during fitting (for later alignment).
    """
    df_train_mat, _ = _prepare_imputation_matrix(
        df_train, continuous_vars, ordinal_vars, categorical_vars_for_imputation_model, drop_vars
    )

    mice_imputer = IterativeImputer(
        estimator=ExtraTreesRegressor(
            n_estimators=n_estimators, random_state=random_state, n_jobs=n_jobs
        ),
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
        sample_posterior=False,
        verbose=verbose,
    )
    mice_imputer.fit(df_train_mat)

    # Persist the exact order/identity of training columns for downstream transform alignment
    training_schema = list(df_train_mat.columns)
    return mice_imputer, training_schema


def impute_with_trained_imputer(df,
                                imputer,
                                continuous_vars,
                                ordinal_vars,
                                categorical_vars_for_imputation_model,
                                drop_vars,
                                training_schema):
    """Apply a previously-fitted imputer to a (val/test) dataframe.
    Ensures categorical OHE alignment with the training schema and preserves ordinal rounding.
    Returns an imputed copy of `df`.
    """
    # Build matrix for this split
    df_mat, subject_history_features_list = _prepare_imputation_matrix(
        df, continuous_vars, ordinal_vars, categorical_vars_for_imputation_model, drop_vars
    )

    # Align columns to the training schema: add missing as 0, drop extras, order exactly
    missing_cols = [c for c in training_schema if c not in df_mat.columns]
    for c in missing_cols:
        df_mat[c] = 0
    # Drop extras not seen during training
    extra_cols = [c for c in df_mat.columns if c not in training_schema]
    if extra_cols:
        df_mat.drop(columns=extra_cols, inplace=True)
    # Ensure exact column order
    df_mat = df_mat[training_schema]

    # Transform using the fitted imputer
    imputed_array = imputer.transform(df_mat)
    imputed_values_df = pd.DataFrame(imputed_array, columns=training_schema, index=df_mat.index)

    # Write imputed values back into a copy of the original df and keep OHE predictor columns
    out = df.copy()
    for col in imputed_values_df.columns:
        out[col] = imputed_values_df[col]

    # Round ordinals to preserve scale/type semantics
    for var in ordinal_vars:
        if var in out.columns:
            out[var] = out[var].round().astype(int)

    # Clean up temp subject-history features (these are not intended as model inputs)
    out.drop(
        columns=[c for c in subject_history_features_list if c in out.columns],
        inplace=True,
        errors="ignore",
    )

    return out
