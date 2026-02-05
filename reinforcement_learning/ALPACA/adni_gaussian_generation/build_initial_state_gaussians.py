import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import PowerTransformer

# Ensure the packaged ALPACA module is importable whether run via tests or as a script
ALPACA_ROOT = Path(__file__).resolve().parent.parent
if str(ALPACA_ROOT) not in sys.path:
    sys.path.insert(0, str(ALPACA_ROOT))

from ALPACA.state_scaling import manage_state_scaling


TIME_COL = 'months_since_bl'
SUBJECT_COL = 'subject_id'
ADNI_MEM_COL = 'ADNI_MEM'
IMPAIRED_THRESHOLD = -0.1
MAX_COMPONENTS = 10
DATA_PATH = '.'
OUTPUT_FILE_NAME = 'initial_state_gaussians.joblib'


def collect_earliest_visits(
    csv_path: Path,
    use_cols: Iterable[str],
    time_col: str,
) -> pd.DataFrame:
    """
    Read X_train.csv and retain only the earliest visit per subject (in scaled/normalized space).
    For each subject, selects the row with the smallest time_col value as the start state.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"Training data CSV not found at {csv_path}")

    df = pd.read_csv(csv_path, usecols=use_cols)
    df = df.dropna(subset=[SUBJECT_COL, time_col])
    if df.empty:
        raise ValueError("No earliest visits were collected from the training data.")
    
    # Ensure time_col is numeric for proper comparison
    df[time_col] = pd.to_numeric(df[time_col], errors='coerce')
    df = df.dropna(subset=[time_col])
    if df.empty:
        raise ValueError("No valid time_col values found after conversion to numeric.")
    
    # Find the index of the row with minimum time_col for each subject
    idx_min = df.groupby(SUBJECT_COL)[time_col].idxmin()
    
    # Select only those rows to get the earliest visit per subject
    earliest_df = df.loc[idx_min].reset_index(drop=True)
    print(f"Found {earliest_df.shape[0]} earliest visits out of {df.shape[0]} total visits.")
    
    if earliest_df.empty:
        raise ValueError("No earliest visits were collected from the training data.")
    
    return earliest_df


def build_cohort_masks(adni_mem_values: pd.Series, impaired_threshold: float) -> Dict[str, pd.Series]:
    """
    Build boolean masks for each cohort using unscaled ADNI_MEM values.

    Args:
        adni_mem_values: Series containing ADNI_MEM per subject.
        impaired_threshold: Threshold separating impaired vs. healthy cohorts.

    Returns:
        Dict[str, pd.Series]: Boolean masks keyed by cohort name.
    """
    if adni_mem_values.isna().all():
        raise ValueError("ADNI_MEM column contains only NaNs; cannot partition cohorts.")

    mask_all = pd.Series(True, index=adni_mem_values.index)
    impaired_mask = (adni_mem_values <= impaired_threshold).fillna(False)
    healthy_mask = (adni_mem_values > impaired_threshold).fillna(False)
    return {
        'all': mask_all,
        'impaired': impaired_mask,
        'healthy': healthy_mask,
    }


def build_gaussian_artifact_from_earliest(
    earliest_scaled: pd.DataFrame,
    observation_cols: List[str],
    scaler,
    categorical_groups: Optional[Dict[str, List[str]]] = None,
    impaired_threshold: float = IMPAIRED_THRESHOLD,
    max_components: int = 10,
) -> Dict:
    """
    Construct Gaussian mixture parameters for each cohort using earliest visits (unscaled space).
    """
    missing = [c for c in observation_cols if c not in earliest_scaled.columns]
    if missing:
        raise ValueError(f"Missing required columns in earliest visits: {missing}")

    cont_cols = [c for c in observation_cols if c in getattr(scaler, 'feature_names_in_', [])]
    earliest_unscaled = earliest_scaled.copy()
    if cont_cols:
        unscaled = manage_state_scaling(earliest_unscaled[cont_cols], scaler, normalize=False)
        for col in cont_cols:
            earliest_unscaled[col] = unscaled[col]

    # Define the cohorts to build the Gaussian artifact for using unscaled ADNI_MEM values
    if ADNI_MEM_COL not in earliest_unscaled.columns:
        raise ValueError(f"Required column '{ADNI_MEM_COL}' missing from earliest visits.")
    masks = build_cohort_masks(earliest_unscaled[ADNI_MEM_COL], impaired_threshold)

    distributions: Dict[str, Dict[str, object]] = {}
    # Build the Gaussian artifact for each cohort based on the earliest visits
    for cohort_name, mask in masks.items():
        print(f"Building Gaussian artifact for cohort '{cohort_name}'.")
        cohort_df = earliest_unscaled.loc[mask, observation_cols]
        if cohort_df.empty:
            raise ValueError(f"Cohort '{cohort_name}' has no data to estimate a distribution.")
        samples = cohort_df.to_numpy(dtype=np.float64)
        sample_columns = cohort_df.columns.tolist()
        print(f"Sample columns for cohort '{cohort_name}': {sample_columns}")
        if samples.shape[0] < 2:
            raise ValueError(f"Cohort '{cohort_name}' needs at least two rows (found {samples.shape[0]}).")

        # Fit a PowerTransformer to the samples
        pt = PowerTransformer(method='yeo-johnson', standardize=True)
        transformed_samples = pt.fit_transform(samples)
        
        # Model Selection: Iterate through component counts and pick the one with the lowest BIC
        best_gmm = None
        lowest_bic = np.inf
        
        # Determine the search range for components
        max_possible_components = min(max_components, samples.shape[0])
        search_range = range(1, max_possible_components + 1)
        
        print(f"Fitting GMMs for cohort '{cohort_name}' (searching 1-{max_possible_components} components)...")
        
        for n in search_range:
            try:
                gmm = GaussianMixture(
                    n_components=n,
                    covariance_type='full',
                    reg_covar=1e-6,
                    max_iter=500,
                    n_init=10,  # Increased initialization restarts for better stability
                    random_state=42,
                    verbose=0,
                )
                gmm.fit(transformed_samples)
                bic = gmm.bic(transformed_samples)
                if bic < lowest_bic:
                    lowest_bic = bic
                    best_gmm = gmm
            except Exception as e:
                print(f"  Failed to fit GMM with {n} components: {e}")
                continue
                
        if best_gmm is None:
            raise RuntimeError(f"Failed to fit any GMM for cohort '{cohort_name}'.")
            
        print(f"  Selected GMM with {best_gmm.n_components} components (BIC={lowest_bic:.2f})")
        
        gmm = best_gmm
        clusters = []
        for mean, cov, weight in zip(gmm.means_, gmm.covariances_, gmm.weights_):
            clusters.append({
                'mean': mean.astype(float).tolist(),
                'cov': cov.astype(float).tolist(),
                'weight': float(weight),
            })
        distributions[cohort_name] = {
            'num_samples': int(samples.shape[0]),
            'clusters': clusters,
            'power_transformer': pt,
            'sample_columns': sample_columns,  # Keep track of the columns used for sampling
        }

    artifact = {
        'observation_cols': list(observation_cols),
        'y_categorical_groups': categorical_groups or {},
        'impaired_threshold': impaired_threshold,
        'time_col': TIME_COL,
        'subject_col': SUBJECT_COL,
        'covariance_type': 'full',
        'max_components': max_components,
        'distributions': distributions,
    }
    return artifact


def write_artifact(artifact: Dict, output_path: Path) -> None:
    """Serialize the artifact to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_path, compress=True)


def main() -> None:
    data_path = Path(DATA_PATH).resolve()
    schema_path = data_path / 'columns_schema.json'
    scaler_path = data_path / 'scaler_X.joblib'
    training_csv = data_path / 'X_train.csv'
    output_path = data_path / OUTPUT_FILE_NAME

    # Validate required files exist
    if not schema_path.is_file():
        raise FileNotFoundError(f"Schema file not found at {schema_path}")
    if not scaler_path.is_file():
        raise FileNotFoundError(f"Scaler artifact not found at {scaler_path}")

    with open(schema_path, 'r') as f:
        schema = json.load(f)
    observation_cols = schema.get('observation_cols')
    if not observation_cols:
        raise ValueError("Schema is missing 'observation_cols'. Regenerate preprocessing artifacts.")

    categorical_groups = schema.get('y_categorical_groups', {})

    scaler = joblib.load(scaler_path)
    # Preserve schema-defined column order so downstream artifacts align exactly with columns_schema.json
    use_cols: List[str] = list(observation_cols)
    for extra_col in (SUBJECT_COL, TIME_COL, ADNI_MEM_COL):
        if extra_col not in use_cols:
            use_cols.append(extra_col)
    print(f"Using columns (schema order preserved): {use_cols}")
    
    # Filter the visits to only the earliest visit per subject
    earliest_scaled = collect_earliest_visits(training_csv, use_cols=use_cols, time_col=TIME_COL)

    # Build the Gaussian artifact from the earliest visits
    artifact = build_gaussian_artifact_from_earliest(
        earliest_scaled=earliest_scaled,
        observation_cols=observation_cols,
        scaler=scaler,
        categorical_groups=categorical_groups,
        impaired_threshold=IMPAIRED_THRESHOLD,
        max_components=MAX_COMPONENTS,
    )
    write_artifact(artifact, output_path)

    summary = {name: stats['num_samples'] for name, stats in artifact['distributions'].items()}
    print(f"Wrote initial state artifact to {output_path}")
    print(f"Cohort counts: {summary}")


if __name__ == "__main__":
    main()
