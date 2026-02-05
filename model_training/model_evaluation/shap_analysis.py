"""Generate SHAP explanations for the Mixture-of-Experts Transformer forecast.

This script mirrors the configuration used in `train_moe_transformer.py`:
it reconstructs the trained TransformerWithMoE checkpoint, evaluates the
model on a subset of validation samples, and produces SHAP feature importance
plots. A cache of the computed SHAP values is maintained so repeated runs
are fast when neither the data nor the checkpoint has changed.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import torch

# Ensure the parent directory (model_training) is importable
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.moe_transformer import TransformerWithMoE

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join(PROJECT_ROOT, "best_moe_transformer_model.pt")
SCHEMA_PATH = os.path.join(PROJECT_ROOT, "columns_schema.json")
X_VAL_PATH = os.path.join(PROJECT_ROOT, "X_val.csv")
SHAP_PLOTS_DIR = os.path.join(SCRIPT_DIR, "shap_plots")
SHAP_CACHE_PATH = os.path.join(SHAP_PLOTS_DIR, "shap_values_cache.npz")

# SHAP sampling configuration
BACKGROUND_KMEANS = 200
MAX_BACKGROUND_SAMPLES = 500 # Over 200 sounds like it's about right for power
NUM_SAMPLES_TO_EXPLAIN = 150    # Run 50 for sufficient statistical power

# Plot styling
TITLE_FONTSIZE = 18
AXIS_LABEL_FONTSIZE = 14
TICK_LABEL_FONTSIZE = 12
BAR_COLOR = "#2C7FB8"

FEATURE_DISPLAY_OVERRIDES = {
    "ADNI_MEM": "ADNI Mem",
}

OUTPUT_DISPLAY_OVERRIDES = {
    "ADNI_MEM": "ADNI Mem",
}

MODEL_HPARAMS = {
    "d_model": 256,  # will be overridden if checkpoint disagrees
    "nhead": 4,
    "num_layers": 3,  # will be overridden if checkpoint disagrees
    "dim_feedforward": 768,  # will be overridden if checkpoint disagrees
    "dropout": 0.3,
    "num_experts": 8,  # will be overridden if checkpoint disagrees
    "num_experts_per_tok": 2,
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatureData:
    """Hold the validation feature matrix and associated metadata."""

    matrix: np.ndarray
    frame: pd.DataFrame
    feature_names: List[str]
    output_names: List[str]
    sample_indices: pd.Index


@dataclass(frozen=True)
class ModelBundle:
    """Wrapper that keeps the reconstructed model and schema-derived indices."""

    model: TransformerWithMoE
    device: torch.device
    cont_idx: List[int]
    bin_idx: List[int]
    observation_cols: List[str]

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Return model forecasts for the provided feature matrix."""
        if features.ndim == 1:
            features = features.reshape(1, -1)
        x_tensor = torch.from_numpy(features).to(device=self.device, dtype=torch.float32)
        x_tensor = x_tensor.unsqueeze(1)  # (B, 1, F)
        with torch.no_grad():
            seq_len = x_tensor.size(1)
            attn_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=self.device, dtype=torch.bool),
                diagonal=1,
            )
            key_padding_mask = torch.zeros(
                (x_tensor.size(0), seq_len), dtype=torch.bool, device=self.device
            )
            y_full = self.model.infer_observations(
                x_tensor,
                cont_idx=self.cont_idx,
                bin_idx=self.bin_idx,
                out_dim=len(self.observation_cols),
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                apply_sigmoid=True,
            )
        return y_full[:, -1, :].cpu().numpy()

    @property
    def num_outputs(self) -> int:
        """Return the number of outputs produced by the model."""
        return len(self.observation_cols)


@dataclass(frozen=True)
class ShapCacheMetadata:
    """Describe the metadata used to validate cached SHAP values."""

    num_outputs: int
    num_samples: int
    num_features: int
    feature_names: List[str]
    output_names: List[str]
    sample_indices: np.ndarray
    model_mtime: float


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def _load_schema(schema_path: str) -> Dict:
    """Return the schema dictionary from disk."""
    with open(schema_path, "r") as file:
        return json.load(file)


def _coerce_index_list(indices: Optional[Sequence], label: str) -> Optional[List[int]]:
    """Ensure an iterable can be safely interpreted as a list of ints."""
    if indices is None:
        return None
    try:
        return [int(i) for i in indices]
    except Exception as exc:  # pragma: no cover - defensive guard
        raise ValueError(f"Unable to convert {label} to integer index list: {indices}") from exc


def _checkpoint_overrides(state_dict: Dict[str, torch.Tensor]) -> Dict[str, int]:
    """Derive architecture-critical dimensions from the checkpoint weights."""
    overrides: Dict[str, int] = {}
    # d_model is the output dimension of the input projection.
    if "input_proj.weight" in state_dict:
        overrides["d_model"] = int(state_dict["input_proj.weight"].shape[0])
    # Feedforward hidden size lives on the first encoder layer.
    ff_key = "encoder.layers.0.linear1.weight"
    if ff_key in state_dict:
        overrides["dim_feedforward"] = int(state_dict[ff_key].shape[0])
    # Count how many encoder layers exist in the checkpoint.
    layer_ids = {
        int(key.split(".")[2])
        for key in state_dict
        if key.startswith("encoder.layers.") and key.endswith(".linear1.weight")
    }
    if layer_ids:
        overrides["num_layers"] = max(layer_ids) + 1
    # Count MoE experts to ensure gating dimensions match.
    expert_ids = {
        int(key.split(".")[2])
        for key in state_dict
        if key.startswith("moe.experts.") and key.endswith("fc1.weight")
    }
    if expert_ids:
        overrides["num_experts"] = max(expert_ids) + 1
    return overrides


def _ensure_columns(df: pd.DataFrame, required: Sequence[str], df_name: str) -> None:
    """Raise if required columns are missing from a dataframe."""
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"{df_name} missing required columns: {missing}")


def _resolve_shap_array(
    shap_values,
    *,
    num_outputs: int,
    num_samples: int,
    num_features: int,
) -> List[np.ndarray]:
    """
    Normalize the possible SHAP return types to a list per output.

    SHAP offers several multi-output formats; this function standardizes them
    to a list of arrays with shape (num_samples, num_features).
    """
    if isinstance(shap_values, list):
        # Format A: list[num_outputs] with (num_samples, num_features)
        if len(shap_values) == num_outputs and np.shape(shap_values[0]) == (
            num_samples,
            num_features,
        ):
            return [np.array(arr) for arr in shap_values]

        # Format B: list[num_samples] with (num_features, num_outputs)
        if len(shap_values) == num_samples and np.shape(shap_values[0]) == (
            num_features,
            num_outputs,
        ):
            out = [np.zeros((num_samples, num_features)) for _ in range(num_outputs)]
            for sample_idx, sample_vals in enumerate(shap_values):
                for output_idx in range(num_outputs):
                    out[output_idx][sample_idx, :] = sample_vals[:, output_idx]
            return out

    # Fall back to numpy array conversion.
    arr = np.array(shap_values)
    if arr.ndim == 2 and num_outputs == 1:
        return [arr]
    if arr.ndim == 3 and arr.shape == (num_outputs, num_samples, num_features):
        return [arr[idx] for idx in range(num_outputs)]
    if arr.ndim == 3 and arr.shape == (num_samples, num_features, num_outputs):
        return [arr[:, :, idx] for idx in range(num_outputs)]

    raise ValueError(
        f"Unrecognized SHAP value format: type={type(shap_values)}, shape={getattr(arr, 'shape', None)}"
    )


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
def _load_feature_data(schema: Dict) -> FeatureData:
    """Load and validate the validation feature matrix."""
    model_input_cols: List[str] = schema.get("model_input_cols", [])
    if not model_input_cols:
        raise ValueError(f"No model_input_cols defined in schema {SCHEMA_PATH}")
    observation_cols: List[str] = schema.get("observation_cols", [])
    if not observation_cols:
        raise ValueError(f"No observation_cols defined in schema {SCHEMA_PATH}")

    df = pd.read_csv(X_VAL_PATH)
    for column in ("subject_id", "months_since_bl"):
        if column in df.columns:
            df = df.drop(columns=[column])

    _ensure_columns(df, model_input_cols, "X_val.csv")
    feature_df = df[model_input_cols].copy()
    feature_values = feature_df.to_numpy(dtype=np.float32, copy=True)

    if feature_values.shape[0] < NUM_SAMPLES_TO_EXPLAIN:
        raise ValueError(
            f"Not enough validation samples ({feature_values.shape[0]}) to explain "
            f"{NUM_SAMPLES_TO_EXPLAIN} examples."
        )

    return FeatureData(
        matrix=feature_values,
        frame=feature_df,
        feature_names=model_input_cols,
        output_names=observation_cols,
        sample_indices=feature_df.index,
    )


def _build_model_bundle(schema: Dict, device: torch.device) -> ModelBundle:
    """Reconstruct the TransformerWithMoE model from the trained checkpoint."""
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    state_dict = checkpoint["state_dict"]
    ckpt_aux = checkpoint.get("aux", {})

    schema_cont_idx = {
        name: idx for idx, name in enumerate(schema.get("observation_cols", []))
    }
    cont_schema_idx = [
        schema_cont_idx[name]
        for name in schema.get("y_cont_cols", [])
        if name in schema_cont_idx
    ]
    bin_schema_idx = [
        schema_cont_idx[name]
        for name in schema.get("y_bin_cols", [])
        if name in schema_cont_idx
    ]

    cont_idx = _coerce_index_list(ckpt_aux.get("cont_idx"), "aux.cont_idx") or cont_schema_idx
    bin_idx = _coerce_index_list(ckpt_aux.get("bin_idx"), "aux.bin_idx") or bin_schema_idx

    model_cfg = {
        "input_dim": len(schema.get("model_input_cols", [])),
        "out_cont_dim": len(cont_idx),
        "out_bin_dim": len(bin_idx),
        **MODEL_HPARAMS,
    }

    # Allow the checkpoint weights to override the handcrafted defaults.
    override_cfg = _checkpoint_overrides(state_dict)
    model_cfg.update(override_cfg)

    if isinstance(ckpt_aux, dict) and "num_experts_per_tok" in ckpt_aux:
        model_cfg["num_experts_per_tok"] = int(ckpt_aux["num_experts_per_tok"])

    for key, value in override_cfg.items():
        default_val = MODEL_HPARAMS.get(key)
        if default_val is not None and default_val != value:
            print(f"NOTE: Overriding {key} from default {default_val} -> checkpoint {value}.")

    cont_output_cols = schema.get("y_cont_cols", [])
    bin_output_cols = schema.get("y_bin_cols", [])
    if cont_output_cols and model_cfg["out_cont_dim"] != len(cont_output_cols):
        print(
            f"WARNING: Schema continuous outputs ({len(cont_output_cols)}) "
            f"do not match checkpoint head size ({model_cfg['out_cont_dim']}). Using checkpoint sizing."
        )
    if bin_output_cols and model_cfg["out_bin_dim"] != len(bin_output_cols):
        print(
            f"WARNING: Schema binary outputs ({len(bin_output_cols)}) "
            f"do not match checkpoint head size ({model_cfg['out_bin_dim']}). Using checkpoint sizing."
        )

    model = TransformerWithMoE(**model_cfg)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return ModelBundle(
        model=model,
        device=device,
        cont_idx=list(cont_idx),
        bin_idx=list(bin_idx),
        observation_cols=schema.get("observation_cols", []),
    )


# ---------------------------------------------------------------------------
# SHAP cache management
# ---------------------------------------------------------------------------
class ShapValueCache:
    """Persist and retrieve computed SHAP values with metadata validation."""

    def __init__(self, path: str):
        self.path = path

    def load(self, expected: ShapCacheMetadata) -> Optional[List[np.ndarray]]:
        """Return cached SHAP values if metadata matches, else None."""
        if not os.path.exists(self.path):
            return None
        try:
            with np.load(self.path, allow_pickle=True) as cache:
                cached_values = cache["shap_values"]
                cached_feature_names = cache["feature_names"].tolist()
                cached_output_names = cache["output_names"].tolist()
                cached_sample_indices = cache["sample_indices"]
                cached_model_mtime = cache["model_mtime"].item()

                if (
                    cached_values.shape
                    == (expected.num_outputs, expected.num_samples, expected.num_features)
                    and cached_feature_names == expected.feature_names
                    and cached_output_names == expected.output_names
                    and np.array_equal(cached_sample_indices, expected.sample_indices)
                    and float(cached_model_mtime) == float(expected.model_mtime)
                ):
                    print(f"Loaded SHAP values from cache: {self.path}")
                    return [cached_values[idx] for idx in range(cached_values.shape[0])]

                print("SHAP cache metadata mismatch; recomputing SHAP values.")
        except Exception as exc:  # pragma: no cover - defensive guard
            print(f"Failed to load SHAP cache ({exc}); recomputing SHAP values.")
        return None

    def save(self, shap_values: List[np.ndarray], metadata: ShapCacheMetadata) -> None:
        """Persist SHAP values and accompanying metadata to disk."""
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        shap_array = np.stack(shap_values, axis=0)
        np.savez(
            self.path,
            shap_values=shap_array,
            feature_names=np.array(metadata.feature_names),
            output_names=np.array(metadata.output_names),
            sample_indices=metadata.sample_indices,
            model_mtime=np.array(metadata.model_mtime, dtype=np.float64),
        )
        print(f"Cached SHAP values to: {self.path}")


# ---------------------------------------------------------------------------
# SHAP computation
# ---------------------------------------------------------------------------
def _summarize_background(features: np.ndarray, feature_names: List[str], skewed_col: str = "ADNI_MEM") -> np.ndarray:
    """Build a SHAP background dataset using stratified sampling to handle skewed features."""
    import pandas as pd  # Already imported globally, but ensure availability

    df = pd.DataFrame(features, columns=feature_names)
    if skewed_col not in df.columns:
        print(f"Warning: Skewed column '{skewed_col}' not found. Falling back to random sampling.")
        num_bg = min(MAX_BACKGROUND_SAMPLES, len(df))
        indices = np.random.choice(len(df), num_bg, replace=False)
        return df.iloc[indices].values

    # Bin the skewed column into quartiles (or equal bins) for strata
    df["strata"] = pd.qcut(df[skewed_col], q=4, labels=False, duplicates="drop")

    # Calculate proportional sample size per stratum (aim for total ~1000 samples)
    target_size = min(MAX_BACKGROUND_SAMPLES, len(df))
    stratum_sizes = df["strata"].value_counts()
    proportions = stratum_sizes / len(df)

    selected_indices = []
    for stratum in df["strata"].unique():
        stratum_df = df[df["strata"] == stratum]
        n_stratum = int(proportions.get(stratum, 0) * target_size)
        if n_stratum > 0:
            indices = np.random.choice(len(stratum_df), min(n_stratum, len(stratum_df)), replace=False)
            selected_indices.extend(stratum_df.iloc[indices].index.tolist())

    if not selected_indices:
        # Fallback to random if binning failed
        selected_indices = np.random.choice(len(df), target_size, replace=False).tolist()

    background_df = df.iloc[selected_indices].drop(columns=["strata"])
    return background_df.values


def _compute_shap_values(
    bundle: ModelBundle,
    feature_data: FeatureData,
    cache: ShapValueCache,
) -> List[np.ndarray]:
    """Compute SHAP values, using a cache when possible."""
    model_mtime = os.path.getmtime(MODEL_PATH)
    feature_names = feature_data.feature_names
    output_names = feature_data.output_names[: bundle.num_outputs]

    X_explain = feature_data.matrix[:NUM_SAMPLES_TO_EXPLAIN]
    X_explain_idx = feature_data.sample_indices[:NUM_SAMPLES_TO_EXPLAIN]

    metadata = ShapCacheMetadata(
        num_outputs=bundle.num_outputs,
        num_samples=len(X_explain),
        num_features=feature_data.matrix.shape[1],
        feature_names=feature_names,
        output_names=output_names,
        sample_indices=X_explain_idx.to_numpy(),
        model_mtime=float(model_mtime),
    )

    cached = cache.load(metadata)
    if cached is not None:
        return cached

    background_summary = _summarize_background(feature_data.matrix, feature_data.feature_names, skewed_col="ADNI_MEM")  # Adjust skewed_col as needed for your data
    explainer = shap.KernelExplainer(bundle.predict, background_summary)

    print(f"Calculating SHAP values for {len(X_explain)} samples...")
    raw_shap = explainer.shap_values(X_explain)
    shap_values_by_output = _resolve_shap_array(
        raw_shap,
        num_outputs=bundle.num_outputs,
        num_samples=len(X_explain),
        num_features=feature_data.matrix.shape[1],
    )
    cache.save(shap_values_by_output, metadata)
    return shap_values_by_output


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _apply_display_overrides(names: List[str], overrides: Dict[str, str]) -> List[str]:
    """Return display-friendly versions of names with simple replacements."""
    resolved = []
    for name in names:
        display_name = overrides.get(name, name)
        for raw, replacement in overrides.items():
            display_name = display_name.replace(raw, replacement)
        resolved.append(display_name)
    return resolved


def _plot_summary_bars(
    shap_values_by_output: List[np.ndarray],
    feature_data: FeatureData,
    display_feature_names: List[str],
    display_output_names: List[str],
) -> None:
    """Generate per-output SHAP bar plots."""
    os.makedirs(SHAP_PLOTS_DIR, exist_ok=True)
    X_explain = feature_data.matrix[:NUM_SAMPLES_TO_EXPLAIN]

    for i, shap_matrix in enumerate(shap_values_by_output):
        display_output_name = (
            display_output_names[i] if i < len(display_output_names) else f"Output_{i+1}"
        )
        sanitized_display_name = display_output_name.replace("/", "_").replace(" ", "_")

        shap.summary_plot(
            shap_matrix,
            X_explain,
            feature_names=display_feature_names,
            plot_type="bar",
            plot_size=(9, 6),
            color=BAR_COLOR,
            show=False,
        )
        ax = plt.gca()
        ax.set_title(
            f"{display_output_name} Feature Importance",
            fontsize=TITLE_FONTSIZE,
            fontweight="bold",
        )
        ax.set_xlabel("Mean |SHAP Value|", fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_ylabel("Feature", fontsize=AXIS_LABEL_FONTSIZE)
        ax.tick_params(axis="x", labelsize=TICK_LABEL_FONTSIZE)
        ax.tick_params(axis="y", labelsize=TICK_LABEL_FONTSIZE)
        plt.tight_layout()
        plot_path = os.path.join(SHAP_PLOTS_DIR, f"shap_summary_{sanitized_display_name}.png")
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        print(f"Saved plot: {plot_path}")
        plt.close()


def _plot_beeswarm(
    shap_values_by_output: List[np.ndarray],
    feature_data: FeatureData,
    display_feature_names: List[str],
    display_output_names: List[str],
) -> None:
    """Generate per-output SHAP beeswarm plots."""
    os.makedirs(SHAP_PLOTS_DIR, exist_ok=True)
    X_explain = feature_data.matrix[:NUM_SAMPLES_TO_EXPLAIN]

    for i, shap_matrix in enumerate(shap_values_by_output):
        display_output_name = (
            display_output_names[i] if i < len(display_output_names) else f"Output_{i+1}"
        )
        sanitized_display_name = display_output_name.replace("/", "_").replace(" ", "_")

        # Create beeswarm plot
        shap.summary_plot(
            shap_matrix,
            X_explain,
            feature_names=display_feature_names,
            plot_type="dot",  # SHAP uses "dot" for the beeswarm-style summary plot
            plot_size=(10, 8),  # Slightly larger for better visibility
            show=False,
        )
        ax = plt.gca()
        ax.set_title(
            f"{display_output_name} SHAP Value Distribution",
            fontsize=TITLE_FONTSIZE,
            fontweight="bold",
        )
        ax.set_xlabel("SHAP Value (Impact on Model Output)", fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_ylabel("Feature", fontsize=AXIS_LABEL_FONTSIZE)
        ax.tick_params(axis="x", labelsize=TICK_LABEL_FONTSIZE)
        ax.tick_params(axis="y", labelsize=TICK_LABEL_FONTSIZE)
        plt.tight_layout()
        plot_path = os.path.join(SHAP_PLOTS_DIR, f"shap_beeswarm_{sanitized_display_name}.png")
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        print(f"Saved beeswarm plot: {plot_path}")
        plt.close()


def _plot_heatmap(
    shap_values_by_output: List[np.ndarray],
    display_feature_names: List[str],
    display_output_names: List[str],
) -> None:
    """Generate a heatmap showing mean absolute SHAP values."""
    os.makedirs(SHAP_PLOTS_DIR, exist_ok=True)
    shap_array = np.stack(shap_values_by_output, axis=0)
    mean_abs_shap = np.mean(np.abs(shap_array), axis=1)
    heatmap_df = pd.DataFrame(
        mean_abs_shap,
        index=display_output_names[: shap_array.shape[0]],
        columns=display_feature_names,
    )
    fig_width = max(8, len(display_feature_names) * 0.4)
    fig_height = max(4, len(display_output_names[: shap_array.shape[0]]) * 0.6)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    sns.heatmap(
        heatmap_df,
        cmap="YlGnBu",
        ax=ax,
        cbar_kws={"label": "Mean |SHAP Value|"},
    )
    ax.set_title(
        "Input Feature Impact on Forecasted Outputs",
        fontsize=TITLE_FONTSIZE,
        fontweight="bold",
    )
    ax.set_xlabel("Input Feature", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel("Forecasted Output", fontsize=AXIS_LABEL_FONTSIZE)
    ax.tick_params(axis="x", labelsize=TICK_LABEL_FONTSIZE, rotation=60)
    ax.tick_params(axis="y", labelsize=TICK_LABEL_FONTSIZE)
    fig.tight_layout()
    heatmap_path = os.path.join(SHAP_PLOTS_DIR, "shap_feature_output_heatmap.png")
    fig.savefig(heatmap_path, dpi=300, bbox_inches="tight")
    print(f"Saved heatmap: {heatmap_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def run_shap_analysis() -> None:
    """Run the full SHAP workflow from data loading through plotting."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    schema = _load_schema(SCHEMA_PATH)
    feature_data = _load_feature_data(schema)

    bundle = _build_model_bundle(schema, device)
    print(f"Detected {bundle.num_outputs} outputs from the model.")

    cache = ShapValueCache(SHAP_CACHE_PATH)
    shap_values_by_output = _compute_shap_values(bundle, feature_data, cache)

    display_output_names = _apply_display_overrides(
        bundle.observation_cols[: bundle.num_outputs], OUTPUT_DISPLAY_OVERRIDES
    )
    display_feature_names = [
        FEATURE_DISPLAY_OVERRIDES.get(name, name) for name in feature_data.feature_names
    ]

    print(f"Saving SHAP plots to: {SHAP_PLOTS_DIR}")
    _plot_summary_bars(shap_values_by_output, feature_data, display_feature_names, display_output_names)
    _plot_beeswarm(shap_values_by_output, feature_data, display_feature_names, display_output_names)
    _plot_heatmap(shap_values_by_output, display_feature_names, display_output_names)
    print("SHAP analysis complete.")


if __name__ == "__main__":
    run_shap_analysis()
