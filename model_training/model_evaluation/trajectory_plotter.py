from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.preprocessing import StandardScaler

from trajectory_generation import SubjectTrajectoryResult

try:  # pragma: no cover - optional dependency for plotting
    import matplotlib.pyplot as plt
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    plt = None


class TrajectoryPlotter:
    """
    Handles subject-level trajectory visualization for rollout evaluation.

    Encapsulates feature selection, optional scaler diagnostics, and per-figure styling
    so rollout_evaluation.py can remain focused on orchestration.
    """

    def __init__(
        self,
        *,
        features_to_plot_requested: Sequence[str],
        state_cols: Sequence[str],
        time_col: str,
        max_subject_plots: int,
        display_overrides: Optional[Dict[str, str]] = None,
        scaler_X: Optional[StandardScaler] = None,
        scaler_y: Optional[StandardScaler] = None,
        title_fontsize: int = 18,
        subtitle_fontsize: int = 16,
        axis_label_fontsize: int = 14,
        tick_label_fontsize: int = 12,
        legend_fontsize: int = 12,
    ) -> None:
        self.features_to_plot_requested = list(features_to_plot_requested)
        self.state_cols = list(state_cols)
        self.time_col = time_col
        self.max_subject_plots = max_subject_plots
        self.display_overrides = display_overrides or {}
        self.scaler_X = scaler_X
        self.scaler_y = scaler_y
        self.title_fontsize = title_fontsize
        self.subtitle_fontsize = subtitle_fontsize
        self.axis_label_fontsize = axis_label_fontsize
        self.tick_label_fontsize = tick_label_fontsize
        self.legend_fontsize = legend_fontsize
        self.plots_generated = 0

    @staticmethod
    def _require_matplotlib() -> None:
        """Require matplotlib for visualization."""
        if plt is None:
            raise ImportError(
                "matplotlib is required for trajectory plotting. "
                "Install via `pip install matplotlib` (or conda equivalent), or set max_subject_plots=0."
            )

    def _has_remaining_capacity(self) -> bool:
        return self.max_subject_plots <= 0 or self.plots_generated < self.max_subject_plots

    def plot_subject(self, subject_id: str, trajectory_result: SubjectTrajectoryResult) -> bool:
        """
        Plot scaled/unscaled trajectories for a single subject.

        Returns:
            bool: True if a plot was generated, False otherwise (e.g., no requested features).
        """
        if not self._has_remaining_capacity():
            return False

        self._require_matplotlib()

        available_features = [f for f in self.features_to_plot_requested if f in self.state_cols]
        if (
            self.time_col not in available_features
            and self.time_col in trajectory_result.predicted_scaled_df.columns
        ):
            if self.time_col in self.features_to_plot_requested or True:
                available_features.append(self.time_col)

        if not available_features:
            print(
                f"No requested or available features for plotting for subject {subject_id}. "
                "Skipping plot generation for this subject."
            )
            return False

        num_features = len(available_features)
        fig, axes = plt.subplots(num_features, 2, figsize=(14, 6 * num_features))
        if num_features == 1:
            axes = np.expand_dims(axes, axis=0)
        fig.suptitle(
            f"Subject {subject_id} Trajectory Comparison",
            fontsize=self.title_fontsize,
            fontweight="bold",
        )
        time_indices = range(trajectory_result.timepoints)

        if self.plots_generated == 0 and available_features:
            self._print_scaler_debug(available_features, trajectory_result)

        for i, feature_name in enumerate(available_features):
            display_feature = self.display_overrides.get(feature_name, feature_name)
            ax_unscaled = axes[i, 0]

            true_values_unscaled = trajectory_result.true_unscaled_df[feature_name]
            predicted_values_unscaled = trajectory_result.predicted_unscaled_df[feature_name]
            try:
                _eq_true = np.allclose(
                    true_values_unscaled.to_numpy(dtype=float),
                    trajectory_result.true_scaled_df[feature_name].to_numpy(dtype=float),
                    atol=1e-6,
                    rtol=1e-6,
                )
                _eq_pred = np.allclose(
                    predicted_values_unscaled.to_numpy(dtype=float),
                    trajectory_result.predicted_scaled_df[feature_name].to_numpy(dtype=float),
                    atol=1e-6,
                    rtol=1e-6,
                )
            except Exception:
                _eq_true = _eq_pred = False

            ax_unscaled.plot(
                time_indices,
                true_values_unscaled,
                label=f"True Trajectory{' [same]' if _eq_true else ''}",
                marker="o",
                linestyle="-",
            )
            ax_unscaled.plot(
                time_indices,
                predicted_values_unscaled,
                label=f"Predicted Trajectory{' [same]' if _eq_pred else ''}",
                marker="x",
                linestyle="--",
            )
            ax_unscaled.set_title(
                f"{display_feature} (Original Units)",
                fontsize=self.subtitle_fontsize,
            )
            ax_unscaled.set_xlabel("Visit Number", fontsize=self.axis_label_fontsize)
            ax_unscaled.set_ylabel("Value", fontsize=self.axis_label_fontsize)
            ax_unscaled.legend(fontsize=self.legend_fontsize)
            ax_unscaled.grid(True, alpha=0.3)
            ax_unscaled.tick_params(axis="both", labelsize=self.tick_label_fontsize)

            ax_scaled = axes[i, 1]
            true_values_scaled = trajectory_result.true_scaled_df[feature_name]
            predicted_values_scaled = trajectory_result.predicted_scaled_df[feature_name]
            ax_scaled.plot(
                time_indices,
                true_values_scaled,
                label="True Trajectory (Scaled)",
                marker="o",
                linestyle="-",
            )
            ax_scaled.plot(
                time_indices,
                predicted_values_scaled,
                label="Predicted Trajectory (Scaled)",
                marker="x",
                linestyle="--",
            )
            ax_scaled.set_title(
                f"{display_feature} (Standardized)",
                fontsize=self.subtitle_fontsize,
            )
            ax_scaled.set_xlabel("Visit Number", fontsize=self.axis_label_fontsize)
            ax_scaled.set_ylabel("Z-Score", fontsize=self.axis_label_fontsize)
            ax_scaled.legend(fontsize=self.legend_fontsize)
            ax_scaled.grid(True, alpha=0.3)
            ax_scaled.tick_params(axis="both", labelsize=self.tick_label_fontsize)

        fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()
        self.plots_generated += 1
        return True

    def _print_scaler_debug(
        self,
        available_features_for_plot: Sequence[str],
        trajectory_result: SubjectTrajectoryResult,
    ) -> None:
        """Log scaling diagnostics for the first plotted subject."""
        try:
            for sample_feat in available_features_for_plot:
                tvu = trajectory_result.true_unscaled_df[sample_feat]
                pvu = trajectory_result.predicted_unscaled_df[sample_feat]
                tvs = trajectory_result.true_scaled_df[sample_feat]
                pvs = trajectory_result.predicted_scaled_df[sample_feat]
                print(
                    f"Scaling check [{sample_feat}]: "
                    f"true_scaled[min,max]=({tvs.min():.4g},{tvs.max():.4g}), "
                    f"true_unscaled[min,max]=({tvu.min():.4g},{tvu.max():.4g}); "
                    f"pred_scaled[min,max]=({pvs.min():.4g},{pvs.max():.4g}), "
                    f"pred_unscaled[min,max]=({pvu.min():.4g},{pvu.max():.4g})"
                )
                if self.scaler_X and hasattr(self.scaler_X, "feature_names_in_"):
                    scaler_X_features = list(self.scaler_X.feature_names_in_)
                    if sample_feat in scaler_X_features:
                        j = scaler_X_features.index(sample_feat)
                        scaler_X_mean = getattr(self.scaler_X, "mean_", [None] * len(scaler_X_features))
                        scaler_X_scale = getattr(self.scaler_X, "scale_", [None] * len(scaler_X_features))
                        print(
                            f"  scaler_X: mean={scaler_X_mean[j] if scaler_X_mean is not None else 'NA'}, "
                            f"scale={scaler_X_scale[j] if scaler_X_scale is not None else 'NA'}"
                        )
                if self.scaler_y and hasattr(self.scaler_y, "feature_names_in_"):
                    scaler_y_features = list(self.scaler_y.feature_names_in_)
                    if sample_feat in scaler_y_features:
                        j = scaler_y_features.index(sample_feat)
                        scaler_y_mean = getattr(self.scaler_y, "mean_", [None] * len(scaler_y_features))
                        scaler_y_scale = getattr(self.scaler_y, "scale_", [None] * len(scaler_y_features))
                        print(
                            f"  scaler_y: mean={scaler_y_mean[j] if scaler_y_mean is not None else 'NA'}, "
                            f"scale={scaler_y_scale[j] if scaler_y_scale is not None else 'NA'}"
                        )
        except Exception as exc:
            print(f"Scaling debug failed: {exc}")
