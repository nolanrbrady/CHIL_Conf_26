import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA

from build_initial_state_gaussians import (
    ADNI_MEM_COL,
    IMPAIRED_THRESHOLD,
    SUBJECT_COL,
    TIME_COL,
    build_cohort_masks,
    collect_earliest_visits,
)
from state_scaling import manage_state_scaling


DATA_PATH = '.'
SAMPLE_SIZE = 100
RANDOM_SEED = 13
CLUSTER_ID = 'all'


def validate_synthetic_data(df_real: pd.DataFrame, df_synth: pd.DataFrame) -> None:
    """
    Runs a 3-part validation suite: 
    1. Distribution Similarity (KS Test)
    2. Correlation Structure Preservation
    3. Global Manifold Overlap (PCA)
    """
    df_real = df_real.copy()
    df_synth = df_synth.copy()

    # --- 1. Distribution Similarity (KS Test) ---
    print("--- 1. Marginal Distribution Checks (KS Test) ---")
    ks_results = []
    for col in df_real.columns:
        # Statistic: Distance between CDFs (lower is better)
        # P-value: Probability they are from same distribution (higher is better)
        stat, p_value = ks_2samp(df_real[col], df_synth[col])
        ks_results.append({'Feature': col, 'KS_Stat': stat, 'P_Value': p_value})
    
    ks_df = pd.DataFrame(ks_results)
    print(ks_df.sort_values('P_Value').head(5)) # Show worst 5 features
    print(f"\nAverage KS Statistic: {ks_df['KS_Stat'].mean():.4f} (Lower is better, <0.1 is ideal)")

    # --- 2. Correlation Structure (The Heatmaps) ---
    print("\n--- 2. Checking Correlation Structure ---")
    
    # Identify columns with zero variance (constant values) that would cause NaN in correlations
    real_var = df_real.var()
    synth_var = df_synth.var()
    constant_cols_real = real_var[real_var == 0].index.tolist()
    constant_cols_synth = synth_var[synth_var == 0].index.tolist()
    constant_cols = list(set(constant_cols_real + constant_cols_synth))
    
    if constant_cols:
        print(f"Warning: Found {len(constant_cols)} constant columns (zero variance): {constant_cols}")
        print("These columns will be excluded from correlation analysis.")
        # Exclude constant columns for correlation computation
        df_real_corr = df_real.drop(columns=constant_cols, errors='ignore')
        df_synth_corr = df_synth.drop(columns=constant_cols, errors='ignore')
    else:
        df_real_corr = df_real
        df_synth_corr = df_synth
    
    # Compute correlations, handling any remaining NaN values
    corr_real = df_real_corr.corr()
    corr_synth = df_synth_corr.corr()
    corr_diff = corr_real - corr_synth  # The difference matrix
    
    # Check for NaN values in correlation matrices
    nan_mask = corr_diff.isna()
    if nan_mask.any().any():
        nan_count = nan_mask.sum().sum()
        print(f"Warning: Found {nan_count} NaN values in correlation difference matrix.")
        print("These will be excluded from Frobenius norm calculation.")
        # Fill NaN with 0 for visualization, but exclude from norm calculation
        corr_diff_vis = corr_diff.fillna(0)
    else:
        corr_diff_vis = corr_diff
    
    # Plotting
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    
    sns.heatmap(corr_real, ax=ax[0], cmap='coolwarm', vmin=-1, vmax=1, cbar=False)
    ax[0].set_title("Real Data Correlations")
    
    sns.heatmap(corr_synth, ax=ax[1], cmap='coolwarm', vmin=-1, vmax=1, cbar=False)
    ax[1].set_title("Synthetic Data Correlations")
    
    # The crucial plot: Difference
    sns.heatmap(corr_diff_vis, ax=ax[2], cmap='seismic', vmin=-0.5, vmax=0.5)
    ax[2].set_title("Difference (Real - Synth)\n(White/Zero is Good)")
    
    plt.tight_layout()
    plt.show()
    
    # Frobenius Norm (Single number summary of correlation error)
    # Only compute on non-NaN values
    corr_diff_valid = corr_diff.values[~np.isnan(corr_diff.values)]
    if len(corr_diff_valid) > 0:
        frob_error = np.linalg.norm(corr_diff_valid)
        print(f"Correlation Matrix Distance (Frobenius Norm): {frob_error:.4f}")
    else:
        print("Correlation Matrix Distance (Frobenius Norm): Cannot compute (all values are NaN)")

    # --- 3. Global Manifold Check (PCA) ---
    print("\n--- 3. Checking Global Overlap (PCA) ---")
    # Combine data with labels
    df_real['Type'] = 'Real'
    df_synth['Type'] = 'Synthetic'
    combined = pd.concat([df_real, df_synth], axis=0, ignore_index=True)
    
    # Fit PCA
    features = [c for c in combined.columns if c != 'Type']
    pca = PCA(n_components=2)
    coords = pca.fit_transform(combined[features])
    
    # Plot
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=coords[:,0], y=coords[:,1], hue=combined['Type'], alpha=0.3)
    plt.title("PCA Projection: Do the clouds overlap?")
    plt.show()


def load_schema_and_scaler(data_path: Path) -> Tuple[Dict, object]:
    """Load the preprocessing schema and feature scaler artifacts."""
    schema_path = data_path / 'columns_schema.json'
    scaler_path = data_path / 'scaler_X.joblib'
    if not schema_path.is_file():
        raise FileNotFoundError(f"Schema file not found at {schema_path}")
    if not scaler_path.is_file():
        raise FileNotFoundError(f"Scaler artifact not found at {scaler_path}")
    with open(schema_path, 'r') as f:
        schema = json.load(f)
    scaler = joblib.load(scaler_path)
    return schema, scaler


def load_variable_bounds(data_path: Path) -> pd.DataFrame:
    """Load ADNI variable bounds for clipping sampled patients."""
    bounds_path = data_path / 'ADNI_Variable_Bounds.csv'
    if not bounds_path.is_file():
        raise FileNotFoundError(f"Variable bounds CSV not found at {bounds_path}")
    return pd.read_csv(bounds_path, index_col=0)


def validate_bounds_coverage(bounds: pd.DataFrame, required_cols: Iterable[str]) -> None:
    """Ensure the bounds file includes every required feature."""
    missing = [col for col in required_cols if col not in bounds.index]
    if missing:
        raise ValueError(
            "Variable bounds are missing required columns: "
            f"{missing}. Regenerate preprocessing artifacts to refresh ADNI_Variable_Bounds.csv."
        )


def enforce_categorical_groups(df: pd.DataFrame, groups: Dict[str, List[str]]) -> pd.DataFrame:
    """Project categorical groups to a valid one-hot encoding."""
    if not groups:
        return df
    df = df.copy()
    for _, cols in groups.items():
        active_cols = [c for c in cols if c in df.columns]
        if not active_cols:
            continue
        values = df[active_cols].to_numpy(dtype=float)
        values = np.nan_to_num(values, nan=0.0)
        max_indices = np.argmax(values, axis=1)
        df[active_cols] = 0.0
        for idx, col in enumerate(active_cols):
            df.loc[max_indices == idx, col] = 1.0
    return df


def clip_to_bounds(df: pd.DataFrame, bounds: pd.DataFrame) -> pd.DataFrame:
    """Clip DataFrame values to ADNI bounds where available."""
    df = df.copy()
    for col in df.columns:
        if col in bounds.index:
            lower = float(bounds.loc[col, 'lower_bound'])
            upper = float(bounds.loc[col, 'upper_bound'])
            df[col] = df[col].clip(lower, upper)
    return df


def sample_real_start_states(
    data_path: Path,
    observation_cols: List[str],
    scaler,
    sample_size: int,
    random_seed: int,
    categorical_groups: Dict[str, List[str]],
    bounds: pd.DataFrame,
    cohort: str,
    impaired_threshold: float,
) -> pd.DataFrame:
    """Sample patient start states from earliest visits stored in X_train.csv."""
    if cohort not in ('all', 'impaired', 'healthy'):
        raise ValueError(f"Unsupported cohort '{cohort}'. Must be one of: all, impaired, healthy.")
    csv_path = data_path / 'X_train.csv'
    use_cols = list(observation_cols)
    for extra in (SUBJECT_COL, TIME_COL):
        if extra not in use_cols:
            use_cols.append(extra)
    earliest_scaled = collect_earliest_visits(csv_path, use_cols=use_cols, time_col=TIME_COL)
    if earliest_scaled.empty:
        raise ValueError("No earliest visits available to sample real start states.")
    cont_cols = [c for c in observation_cols if c in getattr(scaler, 'feature_names_in_', [])]
    earliest_unscaled = earliest_scaled.copy()
    if cont_cols:
        earliest_unscaled.loc[:, cont_cols] = manage_state_scaling(
            earliest_unscaled[cont_cols], scaler, normalize=False
        )[cont_cols]
    if ADNI_MEM_COL not in earliest_unscaled.columns:
        raise ValueError(f"Required column '{ADNI_MEM_COL}' missing from earliest visits.")
    masks = build_cohort_masks(earliest_unscaled[ADNI_MEM_COL], impaired_threshold)
    cohort_mask = masks.get(cohort)
    if cohort_mask is None:
        raise ValueError(f"Cohort '{cohort}' not recognized in cohort mask builder.")
    cohort_df = earliest_unscaled.loc[cohort_mask, observation_cols]
    if cohort_df.empty:
        raise ValueError(f"No earliest visits available for cohort '{cohort}'.")
    rng = np.random.default_rng(random_seed)
    sample_n = min(sample_size, len(cohort_df))
    if sample_n == 0:
        raise ValueError(f"Cannot draw any samples for cohort '{cohort}'.")
    sampled = cohort_df.sample(n=sample_n, random_state=int(rng.integers(0, 1_000_000)))
    sampled = enforce_categorical_groups(sampled, categorical_groups)
    sampled = clip_to_bounds(sampled, bounds)
    return sampled.astype(np.float32)


def sample_gmm_start_states(
    data_path: Path,
    observation_cols: List[str],
    categorical_groups: Dict[str, List[str]],
    bounds: pd.DataFrame,
    cohort: str,
    sample_size: int,
    random_seed: int,
) -> pd.DataFrame:
    """Sample patient start states from the stored Gaussian mixture artifact."""
    artifact_path = data_path / 'initial_state_gaussians.joblib'
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Gaussian artifact not found at {artifact_path}")
    
    # Load artifact using joblib (it contains the PowerTransformer object)
    artifact = joblib.load(artifact_path)

    artifact_cols = artifact.get('observation_cols', [])
    if artifact_cols != observation_cols:
        raise ValueError("Observation columns in Gaussian artifact do not match columns_schema.json.")
    
    distributions = artifact.get('distributions', {})
    cohort_stats = distributions.get(cohort)
    if cohort_stats is None:
        raise ValueError(f"Cohort '{cohort}' not found in Gaussian artifact.")
    clusters = cohort_stats.get('clusters', [])
    if not clusters:
        raise ValueError(f"Cohort '{cohort}' is missing Gaussian mixture clusters.")

    rng = np.random.default_rng(random_seed)
    
    # Extract cluster weights and normalize to ensure they sum to 1
    weights = np.array([cluster['weight'] for cluster in clusters], dtype=float)
    weights = weights / weights.sum()  # Normalize to ensure proper probability distribution
    
    # Pre-compute cluster indices for efficient weighted sampling
    cluster_indices = np.arange(len(clusters))
    
    samples = []
    for _ in range(sample_size):
        # Sample cluster index based on component weights
        cluster_idx = rng.choice(cluster_indices, p=weights)
        cluster = clusters[cluster_idx]
        mean = np.asarray(cluster['mean'], dtype=float)
        cov = np.asarray(cluster['cov'], dtype=float)
        draw = rng.multivariate_normal(mean, cov)
        samples.append(draw)
    
    # Inverse transform if PowerTransformer is present in the cohort stats
    power_transformer = cohort_stats.get('power_transformer')
    if power_transformer is not None:
        samples = power_transformer.inverse_transform(samples)
        
    sampled = pd.DataFrame(samples, columns=observation_cols)
    sampled = enforce_categorical_groups(sampled, categorical_groups)
    sampled = clip_to_bounds(sampled, bounds)
    return sampled.astype(np.float32)


def main() -> None:
    print(f"Validating {CLUSTER_ID} cluster.")
    print(f"Sampling {SAMPLE_SIZE} patient states.")
    print(f"Using random seed {RANDOM_SEED}.")

    """Entry point for validating Gaussian mixture sampling."""
    data_path = Path(DATA_PATH).resolve()
    schema, scaler = load_schema_and_scaler(data_path)
    observation_cols = schema.get('observation_cols')
    if not observation_cols:
        raise ValueError("Schema is missing 'observation_cols'. Regenerate preprocessing artifacts.")
    categorical_groups = schema.get('y_categorical_groups', {})
    bounds = load_variable_bounds(data_path)
    cont_obs_cols = schema.get('cont_obs_cols', observation_cols)
    validate_bounds_coverage(bounds, cont_obs_cols)

    real_df = sample_real_start_states(
        data_path=data_path,
        observation_cols=observation_cols,
        scaler=scaler,
        sample_size=SAMPLE_SIZE,
        random_seed=RANDOM_SEED,
        categorical_groups=categorical_groups,
        bounds=bounds,
        cohort=CLUSTER_ID,
        impaired_threshold=IMPAIRED_THRESHOLD,
    )
    gmm_df = sample_gmm_start_states(
        data_path=data_path,
        observation_cols=observation_cols,
        categorical_groups=categorical_groups,
        bounds=bounds,
        cohort=CLUSTER_ID,
        sample_size=SAMPLE_SIZE,
        random_seed=RANDOM_SEED,
    )
    print(f"Sampled {len(real_df)} real patients and {len(gmm_df)} synthetic patients for validation.")
    validate_synthetic_data(real_df, gmm_df)


if __name__ == "__main__":
    main()
