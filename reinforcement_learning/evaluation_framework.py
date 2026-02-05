#!/usr/bin/env python3
"""
Shared Policy Evaluation Framework
=================================

This module centralizes the shared evaluation logic used by
reinforcement_learning/benchmark_rl_algorithms.py and
treatment_comparison/benchmark_policies.py to keep behavior DRY and in sync.

It provides:
- Lightweight policy adapters with a common `predict(obs, deterministic=True, env=None)` signature
- A PolicyEvaluator that runs deterministic comparisons,
  analyzes results, creates visualizations, and performs brain-reserve analysis.

Logic is adapted from the original benchmark scripts while focusing on
deterministic policy evaluation.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from tqdm.auto import tqdm

import matplotlib.pyplot as plt
import seaborn as sns


PLOT_TITLE_FONTSIZE = 24
SUBPLOT_TITLE_FONTSIZE = 24
AXIS_LABEL_FONTSIZE = 18
TICK_LABEL_FONTSIZE = 18
LEGEND_FONTSIZE = 24

DISPLAY_LABEL_OVERRIDES = {
    "ADNI_MEM": "ADNI Mem",
}


# -- Policy interface and adapters -------------------------------------------------

class PolicyAdapter:
    """Unified policy adapter interface.

    Subclasses must implement `predict(obs, deterministic=True, env=None)`
    and return a binary action array compatible with the ALPACA environment.
    """

    def __init__(self, name: str):
        self.name = name

    def predict(self, obs: np.ndarray, deterministic: bool = True, env: Any = None) -> np.ndarray:
        raise NotImplementedError


class SB3PolicyAdapter(PolicyAdapter):
    """Adapter for Stable-Baselines3 policies with optional VecNormalize.

    Parameters
    - name: policy name used in reports
    - model: SB3 model instance (e.g., PPO.load(...))
    - normalizer: Optional VecNormalize instance to normalize observations
    """

    def __init__(
        self,
        name: str,
        model: Any,
        normalizer: Any = None,
        action_postprocessor: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ):
        super().__init__(name)
        self.model = model
        self.normalizer = normalizer
        self.action_postprocessor = action_postprocessor

    def predict(self, obs: np.ndarray, deterministic: bool = True, env: Any = None) -> np.ndarray:
        if self.normalizer is not None and hasattr(self.normalizer, "normalize_obs"):
            norm_obs = self.normalizer.normalize_obs(obs.reshape(1, -1))[0]
            action, _ = self.model.predict(norm_obs, deterministic=deterministic)
        else:
            action, _ = self.model.predict(obs, deterministic=deterministic)
        action_array = np.asarray(action)
        if action_array.ndim > 1:
            action_array = action_array.squeeze()
        if self.action_postprocessor is not None:
            processed = self.action_postprocessor(action_array)
            return np.asarray(processed)
        return action_array


class BDQPolicyAdapter(PolicyAdapter):
    """Adapter for BDQAgent checkpoints loaded via `load_bdq_artifacts`."""

    def __init__(self, name: str, agent: Any, normalizer: Any = None):
        super().__init__(name)
        self.agent = agent
        self.normalizer = normalizer
        # Ensure deterministic predictions by default
        if hasattr(self.agent, "eps"):
            self.agent.eps = 0.0

    def predict(self, obs: np.ndarray, deterministic: bool = True, env: Any = None) -> np.ndarray:
        if not deterministic:
            raise ValueError("BDQPolicyAdapter only supports deterministic evaluation.")
        processed = np.asarray(obs, dtype=np.float32)
        if self.normalizer is not None and hasattr(self.normalizer, "normalize_obs"):
            processed = self.normalizer.normalize_obs(processed.reshape(1, -1))[0]
        action = self.agent._select_action(processed, deterministic=True)
        return np.asarray(action, dtype=int)


def sac_action_postprocessor(action: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Map continuous SAC outputs back to MultiBinary actions.

    Mirrors the logic from MultiBinaryToBoxWrapper used during training:
    - Clip the raw action to [-5, 5] for numerical safety
    - Apply tanh to squash to [-1, 1], then map into [0, 1]
    - Threshold at 0.5 to obtain the discrete 0/1 medication activations
    """

    clipped = np.clip(action.astype(np.float32), -5.0, 5.0)
    normalized = (np.tanh(clipped) + 1.0) / 2.0
    discrete = (normalized > threshold).astype(int)
    return discrete


class NoMedicationPolicyAdapter(PolicyAdapter):
    """Baseline policy that always selects 'No Medication_active' if present."""

    def __init__(self, action_names: List[str]):
        super().__init__(name="NoMed")
        self.action_names = action_names
        self._action = np.zeros(len(action_names), dtype=int)
        idx = action_names.index("No Medication_active")
        self._action[idx] = 1

    def predict(self, obs: np.ndarray, deterministic: bool = True, env: Any = None) -> np.ndarray:
        return self._action.copy()


class SingleActionPolicyAdapter(PolicyAdapter):
    """Deterministic policy that activates a single named medication."""

    def __init__(self, name: str, action_names: List[str], target_action: str):
        super().__init__(name)
        self.action_names = action_names
        self.target_action = target_action
        self._action = np.zeros(len(action_names), dtype=int)
        if target_action not in action_names:
            raise ValueError(f"Action '{target_action}' not found in action space")
        idx = action_names.index(target_action)
        self._action[idx] = 1

    def predict(self, obs: np.ndarray, deterministic: bool = True, env: Any = None) -> np.ndarray:
        return self._action.copy()


class ClinicianPolicyAdapter(PolicyAdapter):
    """Adapter for a provided clinician policy with deterministic inference.

    The underlying `clinician_policy` must provide:
        predict(state: np.ndarray, env) -> np.ndarray
    """

    def __init__(
        self,
        name: str,
        clinician_policy: Any,
    ):
        super().__init__(name)
        self.clinician_policy = clinician_policy

    def predict(self, obs: np.ndarray, deterministic: bool = True, env: Any = None) -> np.ndarray:
        if not deterministic:
            raise ValueError("Stochastic policy evaluation is no longer supported.")
        return self.clinician_policy.predict(obs, env)


class HeuristicMemPolicyAdapter(PolicyAdapter):
    """
    Triggers AD treatment when the cognitive score drops below a threshold.
    Based on literature from:
    - https://pmc.ncbi.nlm.nih.gov/articles/PMC6484274/
    - https://www.nice.org.uk/guidance/ta217/chapter/1-Recommendations
    - https://link.springer.com/article/10.1007/s11682-012-9186-z/tables/1
    - https://link.springer.com/article/10.1007/s11682-012-9186-z

    Where AD treatment is indicated started at mild AD symptoms. Mild AD is defined as ADNI_Mem
    of -0.1 or lower by authors of ADNI-Mem composite variable

    """

    def __init__(
        self,
        name: str,
        action_names: List[str],
        observation_names: List[str],
        metric_name: str = "ADNI_MEM",
        target_action: str = "AD Treatment_active",
        threshold: float = -0.1,
    ):
        super().__init__(name)
        if metric_name not in observation_names:
            raise ValueError(f"Metric '{metric_name}' not found in observation space")
        if target_action not in action_names:
            raise ValueError(f"Action '{target_action}' not found in action space")
        if "No Medication_active" not in action_names:
            raise ValueError("'No Medication_active' action is required for heuristic policy")
        self.metric_idx = observation_names.index(metric_name)
        self.metric_name = metric_name
        self.action_idx = action_names.index(target_action)
        self.no_med_idx = action_names.index("No Medication_active")
        self.action_names = action_names
        self.threshold = threshold

    def predict(self, obs: np.ndarray, deterministic: bool = True, env: Any = None) -> np.ndarray:
        action = np.zeros(len(self.action_names), dtype=int)
        metric_value = obs[self.metric_idx]
        if np.isnan(metric_value):
            raise ValueError(f"Metric value is NaN for observation {obs} with metric name {self.metric_name}")

        if metric_value < self.threshold:
            action[self.action_idx] = 1
        else:
            action[self.no_med_idx] = 1
        return action


# -- PolicyEvaluator ---------------------------------------------------------------

class PolicyEvaluator:
    """Shared evaluator for running episodes and analyzing results.

    This combines the core logic from the RL and policy benchmark scripts.
    """

    def __init__(self, alpaca_path: str, policies: Dict[str, PolicyAdapter], cohort_type: str = 'all'):
        # Wire up environment
        self.alpaca_path = alpaca_path
        self.policies = policies
        self.cohort_type = cohort_type
        # Import ALPACA env lazily after sys.path update
        current_dir = os.path.dirname(os.path.abspath(__file__))
        if alpaca_path not in sys.path:
            sys.path.append(alpaca_path)
        from ALPACA.alpaca_env import ALPACAEnv  # type: ignore
        self.env_class = ALPACAEnv

        # Create base env to inspect spaces and columns
        original_dir = os.getcwd()
        os.chdir(alpaca_path)
        try:
            self.base_env = ALPACAEnv(cohort_type=self.cohort_type)
        finally:
            os.chdir(original_dir)

        self.action_names = self.base_env.action_cols
        self.observation_names = self.base_env.observation_cols

        # Derive cognitive metric used across scripts
        if "ADNI_MEM" in self.observation_names:
            self.cognitive_metric = "ADNI_MEM"
        else:
            # Fallback to first continuous-looking feature
            raise ValueError("ADNI_MEM is not present in the observation names")
        self.cognitive_metric_display = DISPLAY_LABEL_OVERRIDES.get(self.cognitive_metric, self.cognitive_metric)

        # Storage
        self.results: Dict[str, Dict[str, Any]] = {
            "deterministic": {
                "episodes": [],
                "trajectories": {name: [] for name in self.policies.keys()},
            }
        }
        self._last_seed: Optional[int] = None
        # Runtime control for MC-dropout sampling in env creation (0 disables)
        self._mc_samples_runtime: int = 0

    def _policy_color_map(self) -> Dict[str, str]:
        return {
            "PPO": "#1f77b4",           # blue
            "SAC": "#ff7f0e",           # orange
            "A2C": "#2ca02c",           # green
            "BDQ": "#ff1493",           # magenta
            "NoMed": "#d62728",         # red (legacy label)
            "No Medication": "#d62728",  # red
            "Clinician": "#9467bd",      # purple
            "AD Only": "#8c564b",       # brown
            "Statin Only": "#17becf",   # teal
            "Diabetes Only": "#e377c2", # pink
            "Heuristic": "#bcbd22",     # olive
            "Heuristic (MEM)": "#bcbd22",
        }

    def _format_action_label(self, action_name: str) -> str:
        """Create a multi-line action label to keep heatmaps readable."""

        cleaned = action_name.replace("_active", "").replace("_", " ").strip()
        if not cleaned:
            return action_name
        single_line_overrides = {
            "Diabetes Medication_active",
            "Thyroid Hormone_active",
        }
        if action_name in single_line_overrides:
            return cleaned
        words = cleaned.split()
        lines: List[str] = []
        current_line: List[str] = []
        max_chars = 14
        for word in words:
            tentative = " ".join(current_line + [word])
            if current_line and len(tentative) > max_chars:
                lines.append(" ".join(current_line))
                current_line = [word]
            else:
                current_line.append(word)
        if current_line:
            lines.append(" ".join(current_line))
        return "\n".join(lines)

    # -- Core episode runner --
    def _restore_env_context(self, env: Any, context: Optional[Dict[str, Any]]) -> None:
        """Reapply hidden environment state (e.g., timeline counters) before running an episode."""
        if not context:
            return
        for attr, value in context.items():
            if value is None:
                raise ValueError(f"Required environment context attribute '{attr}' is None. Cannot restore state.")
            if attr == "_seq_inputs":
                env._seq_inputs = [np.array(step, dtype=np.float32) for step in value]  # type: ignore[attr-defined]
            else:
                setattr(env, attr, value)

    def _create_env(self) -> Any:
        original_dir = os.getcwd()
        os.chdir(self.alpaca_path)
        try:
            return self.env_class(
                cohort_type=self.cohort_type,
                mc_samples=int(self._mc_samples_runtime),
            )
        finally:
            os.chdir(original_dir)

    def _clone_initial_context(self, context: Dict[str, Any]) -> Dict[str, Any]:
        cloned: Dict[str, Any] = {}
        for key, value in context.items():
            if isinstance(value, list):
                copied_list = []
                for v in value:
                    if isinstance(v, np.ndarray):
                        copied_list.append(v.astype(np.float32, copy=True))
                    else:
                        copied_list.append(v)
                cloned[key] = copied_list
            elif isinstance(value, np.ndarray):
                cloned[key] = value.astype(np.float32, copy=True)
            else:
                cloned[key] = value
        return cloned

    def _sample_initial_condition(self, rng: Optional[np.random.Generator] = None) -> Dict[str, Any]:
        env = self._create_env()
        seed = None
        if rng is not None:
            seed = int(rng.integers(0, 1_000_000_000))
        obs, _ = env.reset(seed=seed)
        _seq_inputs = getattr(env, "_seq_inputs", None)
        if _seq_inputs is None:
            raise ValueError("Environment does not expose '_seq_inputs' attribute required for context restoration.")
        time_delta_val = getattr(env, "time_delta_val", None)
        if time_delta_val is None:
            raise ValueError("Environment does not expose 'time_delta_val' attribute required for context restoration.")
        context = {
            "_seq_inputs": _seq_inputs if isinstance(_seq_inputs, list) else [],
            "time_delta_val": time_delta_val,
        }
        return {"state": obs.copy(), "context": context}

    def run_episode(
        self,
        env: Any,
        policy_name: str,
        initial_state: Optional[np.ndarray] = None,
        deterministic: bool = True,
        initial_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if policy_name not in self.policies:
            raise ValueError(f"Policy {policy_name} not registered")

        # Reset env
        if initial_state is not None:
            env.state = initial_state.copy()
            env.current_step = 0
            env.done = False
            env.reward = 0
            env.info = {}
            self._restore_env_context(env, initial_context)
            obs = initial_state.copy()
        else:
            obs, _ = env.reset()

        episode_data: Dict[str, Any] = {
            "observations": [obs.copy()],
            "actions": [],
            "rewards": [],
            "cognitive_metric_values": [
                obs[self.observation_names.index(self.cognitive_metric)]
                if self.cognitive_metric in self.observation_names
                else np.nan
            ],
            "info": [],
            "policy": policy_name,
            "deterministic": deterministic,
            "termination_reason": None,
            "constraint_violations": [],
            "out_of_bounds_events": [],
            "uncertainty_info": [],
        }

        policy = self.policies[policy_name]
        for step in range(env.max_episode_length):
            action = policy.predict(obs, deterministic=deterministic, env=env)
            next_obs, reward, done, truncated, info = env.step(action)

            episode_data["actions"].append(action.copy())
            episode_data["rewards"].append(reward)
            episode_data["observations"].append(next_obs.copy())
            if self.cognitive_metric in self.observation_names:
                episode_data["cognitive_metric_values"].append(
                    next_obs[self.observation_names.index(self.cognitive_metric)]
                )
            else:
                episode_data["cognitive_metric_values"].append(np.nan)
            episode_data["info"].append(info)

            if info:
                if "constraint_violation" in info:
                    episode_data["constraint_violations"].append(
                        {"step": step, "violation_type": info["constraint_violation"], "action": action.copy()}
                    )
                if "out_of_bounds_variables" in info:
                    episode_data["out_of_bounds_events"].append(
                        {"step": step, "variables": info["out_of_bounds_variables"]}
                    )
                if "termination_reason" in info:
                    episode_data["termination_reason"] = info["termination_reason"]
                # Optional uncertainty fields recorded by env
                uncertainty_data = {}
                unc_key = f"{self.cognitive_metric.lower()}_uncertainty"
                for key in [unc_key, "mean_cont_uncertainty", "mean_bin_uncertainty"]:
                    if key in info:
                        uncertainty_data[key] = info[key]
                if uncertainty_data:
                    episode_data["uncertainty_info"].append({"step": step, **uncertainty_data})

            obs = next_obs
            if done or truncated:
                if done and not episode_data["termination_reason"]:
                    episode_data["termination_reason"] = "max_episode_length" if truncated else "early_termination"
                break

        # Summaries
        episode_data["total_reward"] = float(np.sum(episode_data["rewards"]))
        episode_data["final_cognitive_metric"] = float(episode_data["cognitive_metric_values"][-1])
        episode_data["cognitive_metric_change"] = float(
            episode_data["cognitive_metric_values"][-1] - episode_data["cognitive_metric_values"][0]
        )
        episode_data["episode_length"] = len(episode_data["actions"])
        return episode_data

    # -- Comparison driver --
    def run_comparison(
        self,
        num_episodes: int = 100,
        seed: int = 42,
    ) -> None:
        np.random.seed(seed)
        self._last_seed = seed
        # Generate initial states and latent context from ALPACA for fair comparison
        initial_conditions: List[Dict[str, Any]] = []
        rng = np.random.default_rng(seed)
        sampling_env = self._create_env()
        for _ in range(num_episodes):
            sample_seed = int(rng.integers(0, 1_000_000_000))
            obs, _ = sampling_env.reset(seed=sample_seed)
            _seq_inputs = getattr(sampling_env, "_seq_inputs", None)
            if _seq_inputs is None:
                raise ValueError("Environment does not expose '_seq_inputs' attribute required for context restoration.")
            time_delta_val = getattr(sampling_env, "time_delta_val", None)
            if time_delta_val is None:
                raise ValueError("Environment does not expose 'time_delta_val' attribute required for context restoration.")
            context = {
                "_seq_inputs": _seq_inputs if isinstance(_seq_inputs, list) else [],
                "time_delta_val": time_delta_val,
            }
            initial_conditions.append({"state": obs.copy(), "context": context})

        for idx in tqdm(range(num_episodes), desc="Evaluating policies", unit="episode"):
            condition = initial_conditions[idx]
            initial_state = condition["state"]
            initial_context = self._clone_initial_context(condition["context"])
            self.results["deterministic"]["episodes"].append(idx)

            for name in self.policies.keys():
                env = self._create_env()
                traj = self.run_episode(
                    env,
                    name,
                    initial_state,
                    deterministic=True,
                    initial_context=self._clone_initial_context(initial_context),
                )
                self.results["deterministic"]["trajectories"][name].append(traj)

    # -- Analysis --
    def analyze_results(self, output_dir: Optional[str] = None) -> Dict[str, Any]:
        if not self.results["deterministic"]["episodes"]:
            raise ValueError("No results to analyze. Run comparison first.")

        analysis: Dict[str, Any] = {}
        analysis["deterministic"] = self._analyze_comparison_type("deterministic")

        # Visualizations and saving
        if output_dir:
            self._create_visualizations(analysis, output_dir)
            self._save_detailed_results(analysis, output_dir)

        # Add brain reserve analysis
        brain_reserve = self.analyze_brain_reserve_patterns(output_dir)
        analysis["brain_reserve_analysis"] = brain_reserve
        return analysis

    @staticmethod
    def _summarize_metric(values: List[float]) -> Dict[str, float]:
        arr = np.asarray(values, dtype=float)
        n = len(arr)
        if n == 0:
            return {"mean": 0.0, "std": 0.0, "se": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
        se = float(std / np.sqrt(n)) if n > 0 else 0.0
        if n > 1 and std > 0.0:
            ci_low, ci_high = stats.t.interval(0.95, df=n - 1, loc=mean, scale=se)
        else:
            ci_low = ci_high = mean
        return {
            "mean": mean,
            "std": std,
            "se": se,
            "ci_lower": float(ci_low),
            "ci_upper": float(ci_high),
        }

    @staticmethod
    def _paired_difference_stats(sample1: List[float], sample2: List[float]) -> Optional[Dict[str, float]]:
        if len(sample1) == 0 or len(sample1) != len(sample2):
            return None
        diff = np.asarray(sample1, dtype=float) - np.asarray(sample2, dtype=float)
        n = len(diff)
        mean = float(np.mean(diff))
        std = float(np.std(diff, ddof=1)) if n > 1 else 0.0
        se = float(std / np.sqrt(n)) if n > 0 else 0.0
        if n > 1 and std > 0.0:
            ci_low, ci_high = stats.t.interval(0.95, df=n - 1, loc=mean, scale=se)
        else:
            ci_low = ci_high = mean
        effect = float(mean / std) if std > 0.0 else 0.0
        return {
            "mean": mean,
            "std": std,
            "se": se,
            "ci_lower": float(ci_low),
            "ci_upper": float(ci_high),
            "effect_size": effect,
            "num_pairs": n,
        }

    @staticmethod
    def _apply_holm_correction(test_groups: Dict[str, List[Dict[str, Any]]], alpha: float = 0.05) -> None:
        for entries in test_groups.values():
            pvals = [e.get("pvalue") for e in entries]
            valid_indices = [i for i, p in enumerate(pvals) if p is not None and not np.isnan(p)]
            if not valid_indices:
                continue
            ordered = sorted(valid_indices, key=lambda idx: pvals[idx])
            m = len(ordered)
            prev_adj = 0.0
            for rank, idx in enumerate(ordered):
                raw_p = pvals[idx]
                if raw_p is None:
                    continue
                adj_p = min(1.0, (m - rank) * raw_p)
                adj_p = max(adj_p, prev_adj)
                entries[idx]["pvalue_holm"] = adj_p
                entries[idx]["significant_holm"] = bool(adj_p < alpha)
                prev_adj = adj_p

    def _analyze_comparison_type(self, comparison_type: str) -> Dict[str, Any]:
        results: Dict[str, Any] = {}

        # Collect per-policy metrics
        policy_metrics: Dict[str, Dict[str, List[float]]] = {}
        for name in self.policies.keys():
            episodes = self.results[comparison_type]["trajectories"][name]
            if not episodes:
                continue
            policy_metrics[name] = {
                "rewards": [ep["total_reward"] for ep in episodes],
                "final_cognitive_metrics": [ep["final_cognitive_metric"] for ep in episodes],
                "cognitive_metric_changes": [ep["cognitive_metric_change"] for ep in episodes],
                "episode_lengths": [ep["episode_length"] for ep in episodes],
                "early_terminations": [ep for ep in episodes if ep["episode_length"] < self.base_env.max_episode_length],
                "constraint_violations": sum(len(ep.get("constraint_violations", [])) for ep in episodes),
                "out_of_bounds_events": sum(len(ep.get("out_of_bounds_events", [])) for ep in episodes),
            }

        # Summary
        results["summary"] = {}
        for name, metrics in policy_metrics.items():
            reward_stats = self._summarize_metric(metrics["rewards"])
            final_metric_stats = self._summarize_metric(metrics["final_cognitive_metrics"])
            change_stats = self._summarize_metric(metrics["cognitive_metric_changes"])
            length_stats = self._summarize_metric(metrics["episode_lengths"])
            results["summary"][name] = {
                "num_episodes": len(metrics["rewards"]),
                "mean_reward": reward_stats["mean"],
                "std_reward": reward_stats["std"],
                "reward_se": reward_stats["se"],
                "reward_ci_lower": reward_stats["ci_lower"],
                "reward_ci_upper": reward_stats["ci_upper"],
                "mean_final_cognitive_metric": final_metric_stats["mean"],
                "std_final_cognitive_metric": final_metric_stats["std"],
                "final_cognitive_metric_se": final_metric_stats["se"],
                "final_cognitive_metric_ci_lower": final_metric_stats["ci_lower"],
                "final_cognitive_metric_ci_upper": final_metric_stats["ci_upper"],
                "mean_cognitive_metric_change": change_stats["mean"],
                "std_cognitive_metric_change": change_stats["std"],
                "cognitive_metric_change_se": change_stats["se"],
                "cognitive_metric_change_ci_lower": change_stats["ci_lower"],
                "cognitive_metric_change_ci_upper": change_stats["ci_upper"],
                "mean_episode_length": length_stats["mean"],
                "std_episode_length": length_stats["std"],
                "episode_length_se": length_stats["se"],
                "episode_length_ci_lower": length_stats["ci_lower"],
                "episode_length_ci_upper": length_stats["ci_upper"],
                "early_termination_rate": len(metrics["early_terminations"]) / max(1, len(metrics["rewards"])),
                "constraint_violations": metrics["constraint_violations"],
                "out_of_bounds_events": metrics["out_of_bounds_events"],
            }

        # Time series of cognitive metric per step (mean ± std)
        names_list = list(self.policies.keys())
        ts_means: Dict[str, np.ndarray] = {}
        ts_stds: Dict[str, np.ndarray] = {}
        ts_counts: Dict[str, np.ndarray] = {}
        ts_ci_lower: Dict[str, np.ndarray] = {}
        ts_ci_upper: Dict[str, np.ndarray] = {}
        max_len = 0
        per_name_series: Dict[str, List[List[float]]] = {}
        for name in names_list:
            eps = self.results[comparison_type]["trajectories"].get(name, [])
            series = [ep.get("cognitive_metric_values", []) for ep in eps]
            per_name_series[name] = series
            if series:
                max_len = max(max_len, max(len(s) for s in series))
        if max_len > 0:
            for name in names_list:
                series = per_name_series.get(name, [])
                if not series:
                    continue
                arr = np.full((len(series), max_len), np.nan, dtype=float)
                for i, s in enumerate(series):
                    arr[i, : len(s)] = s
                ts_means[name] = np.nanmean(arr, axis=0)
                ts_stds[name] = np.nanstd(arr, axis=0)
                counts = np.sum(~np.isnan(arr), axis=0)
                ts_counts[name] = counts.astype(int)
                with np.errstate(invalid="ignore"):
                    sum_sq = np.nansum((arr - ts_means[name]) ** 2, axis=0)
                sample_var = sum_sq / np.where(counts > 1, counts - 1, np.nan)
                sample_std = np.sqrt(sample_var)
                with np.errstate(invalid="ignore", divide="ignore"):
                    sem = sample_std / np.sqrt(np.where(counts > 0, counts, np.nan))
                dof = np.maximum(counts - 1, 1)
                t_multiplier = stats.t.ppf(0.975, dof)
                t_multiplier[counts < 2] = np.nan
                ci_halfwidth = sem * t_multiplier
                ts_ci_lower[name] = ts_means[name] - ci_halfwidth
                ts_ci_upper[name] = ts_means[name] + ci_halfwidth
            results["time_series"] = {
                "names": names_list,
                "means": ts_means,
                "stds": ts_stds,
                "counts": ts_counts,
                "ci_lower": ts_ci_lower,
                "ci_upper": ts_ci_upper,
            }

        # Pairwise statistical tests (paired t-test for related samples)
        results["statistical_tests"] = {}
        holm_groups: Dict[str, List[Dict[str, Any]]] = {}
        names = list(policy_metrics.keys())
        for i, n1 in enumerate(names):
            for n2 in names[i + 1 :]:
                key = f"{n1}_vs_{n2}"
                r1, r2 = policy_metrics[n1]["rewards"], policy_metrics[n2]["rewards"]
                if len(r1) > 1 and len(r2) > 1 and len(r1) == len(r2):
                    # Paired t-test on per-episode total rewards
                    t_r = stats.ttest_rel(r1, r2)
                    reward_stats = self._paired_difference_stats(r1, r2)
                    test_entry = {
                        "statistic": float(t_r.statistic),
                        "pvalue": float(t_r.pvalue),
                        "significant": bool(t_r.pvalue < 0.05),
                    }
                    if reward_stats:
                        test_entry.update(
                            {
                                "mean_diff": reward_stats["mean"],
                                "ci_lower": reward_stats["ci_lower"],
                                "ci_upper": reward_stats["ci_upper"],
                                "effect_size_cohen_d": reward_stats["effect_size"],
                                "num_pairs": reward_stats["num_pairs"],
                            }
                        )
                    results["statistical_tests"].setdefault(key, {})["reward_ttest"] = test_entry
                    holm_groups.setdefault("reward_ttest", []).append(test_entry)
                    # Optional nonparametric paired test as a robustness check
                    try:
                        w_r = stats.wilcoxon(r1, r2, zero_method="wilcox", correction=False)
                        wl_entry = {
                            "statistic": float(w_r.statistic),
                            "pvalue": float(w_r.pvalue),
                            "significant": bool(w_r.pvalue < 0.05),
                        }
                        results["statistical_tests"][key]["reward_wilcoxon"] = wl_entry
                        holm_groups.setdefault("reward_wilcoxon", []).append(wl_entry)
                    except Exception as e:
                        raise ValueError(f"Wilcoxon test failed for reward comparison {key}: {e}") from e

                    # Paired t-test on final cognitive metric per episode
                    c1 = policy_metrics[n1]["final_cognitive_metrics"]
                    c2 = policy_metrics[n2]["final_cognitive_metrics"]
                    t_t = stats.ttest_rel(c1, c2)
                    cog_stats = self._paired_difference_stats(c1, c2)
                    cog_entry = {
                        "statistic": float(t_t.statistic),
                        "pvalue": float(t_t.pvalue),
                        "significant": bool(t_t.pvalue < 0.05),
                    }
                    if cog_stats:
                        cog_entry.update(
                            {
                                "mean_diff": cog_stats["mean"],
                                "ci_lower": cog_stats["ci_lower"],
                                "ci_upper": cog_stats["ci_upper"],
                                "effect_size_cohen_d": cog_stats["effect_size"],
                                "num_pairs": cog_stats["num_pairs"],
                            }
                        )
                    results["statistical_tests"][key]["cognitive_metric_ttest"] = cog_entry
                    holm_groups.setdefault("cognitive_metric_ttest", []).append(cog_entry)
                    try:
                        w_t = stats.wilcoxon(c1, c2, zero_method="wilcox", correction=False)
                        cog_w_entry = {
                            "statistic": float(w_t.statistic),
                            "pvalue": float(w_t.pvalue),
                            "significant": bool(w_t.pvalue < 0.05),
                        }
                        results["statistical_tests"][key]["cognitive_metric_wilcoxon"] = cog_w_entry
                        holm_groups.setdefault("cognitive_metric_wilcoxon", []).append(cog_w_entry)
                    except Exception as e:
                        raise ValueError(f"Wilcoxon test failed for cognitive metric comparison {key}: {e}") from e

                    # Paired tests on cognitive metric change (final - initial) per episode
                    ch1 = policy_metrics[n1]["cognitive_metric_changes"]
                    ch2 = policy_metrics[n2]["cognitive_metric_changes"]
                    t_ch = stats.ttest_rel(ch1, ch2)
                    ch_stats = self._paired_difference_stats(ch1, ch2)
                    ch_entry = {
                        "statistic": float(t_ch.statistic),
                        "pvalue": float(t_ch.pvalue),
                        "significant": bool(t_ch.pvalue < 0.05),
                    }
                    if ch_stats:
                        ch_entry.update(
                            {
                                "mean_diff": ch_stats["mean"],
                                "ci_lower": ch_stats["ci_lower"],
                                "ci_upper": ch_stats["ci_upper"],
                                "effect_size_cohen_d": ch_stats["effect_size"],
                                "num_pairs": ch_stats["num_pairs"],
                            }
                        )
                    results["statistical_tests"][key]["cognitive_change_ttest"] = ch_entry
                    holm_groups.setdefault("cognitive_change_ttest", []).append(ch_entry)
                    try:
                        w_ch = stats.wilcoxon(ch1, ch2, zero_method="wilcox", correction=False)
                        ch_w_entry = {
                            "statistic": float(w_ch.statistic),
                            "pvalue": float(w_ch.pvalue),
                            "significant": bool(w_ch.pvalue < 0.05),
                        }
                        results["statistical_tests"][key]["cognitive_change_wilcoxon"] = ch_w_entry
                        holm_groups.setdefault("cognitive_change_wilcoxon", []).append(ch_w_entry)
                    except Exception as e:
                        raise ValueError(f"Wilcoxon test failed for cognitive change comparison {key}: {e}") from e

        if holm_groups:
            self._apply_holm_correction(holm_groups)

        # Action frequency analysis (as in RL script)
        results["action_analysis"] = {}
        for name in self.policies.keys():
            episodes = self.results[comparison_type]["trajectories"][name]
            if not episodes:
                continue
            all_actions = []
            for ep in episodes:
                all_actions.extend(ep["actions"])
            if not all_actions:
                continue
            freqs = np.mean(all_actions, axis=0)
            results["action_analysis"][name] = {
                "action_frequencies": dict(zip(self.action_names, freqs)),
                "total_actions_per_step": float(np.mean([np.sum(a) for a in all_actions])),
                "most_used_actions": [self.action_names[i] for i in np.argsort(freqs)[-5:][::-1]],
                "least_used_actions": [self.action_names[i] for i in np.argsort(freqs)[:5]],
            }

        # If exactly two policies named like PPO/Clinician, compute disagreement summary like treatment script
        if set(self.policies.keys()) == set(["ppo", "clinician"]):
            ppo_eps = self.results[comparison_type]["trajectories"]["ppo"]
            cli_eps = self.results[comparison_type]["trajectories"]["clinician"]
            # Compute aggregate agreement by action
            agreements: List[np.ndarray] = []
            disagreements_per_step: List[float] = []
            for pe, ce in zip(ppo_eps, cli_eps):
                min_len = min(len(pe["actions"]), len(ce["actions"]))
                p_actions = np.array(pe["actions"][:min_len])
                c_actions = np.array(ce["actions"][:min_len])
                agreements.append(np.mean((p_actions == c_actions), axis=0))
                disagreements_per_step.append(float(np.mean(np.sum(p_actions != c_actions, axis=1))))
            if agreements:
                mean_agree = np.mean(np.stack(agreements, axis=0), axis=0)
                results["pairwise_action_differences"] = {
                    "avg_disagreement_per_step": float(np.mean(disagreements_per_step)),
                    "action_agreement_by_medication": dict(zip(self.action_names, mean_agree)),
                    "most_disagreed_actions": [self.action_names[i] for i in np.argsort(mean_agree)[:5]],
                    "most_agreed_actions": [self.action_names[i] for i in np.argsort(mean_agree)[-5:]],
                }

        return results

    # -- Visualizations (adapted from RL script) --
    def _create_visualizations(self, analysis: Dict[str, Any], output_dir: str) -> None:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        for comparison_type, comp in analysis.items():
            if comparison_type == "brain_reserve_analysis":
                continue
            self._create_performance_plot(comp, output_path / comparison_type, comparison_type)
            self._create_cognitive_metric_plot(comp, output_path / comparison_type, comparison_type)
            self._create_individual_patient_plots(comp, output_path / comparison_type, comparison_type)
            self._create_action_heatmap(comp, output_path / comparison_type, comparison_type)
            self._create_significance_plot(comp, output_path / comparison_type, comparison_type)

    def _create_performance_plot(self, comp: Dict[str, Any], outdir: Path, comparison_type: str) -> None:
        outdir.mkdir(parents=True, exist_ok=True)
        if "summary" not in comp or not comp["summary"]:
            return
        color_map = self._policy_color_map()
        fallback_color = "#4d4d4d"
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(
            f"Policy Performance Summary ({comparison_type.title()} Comparison)",
            fontsize=PLOT_TITLE_FONTSIZE,
            fontweight="bold",
        )
        names = list(comp["summary"].keys())
        bar_colors = [color_map.get(n, fallback_color) for n in names]
        rewards_mean = [comp["summary"][n]["mean_reward"] for n in names]
        rewards_std = [comp["summary"][n]["std_reward"] for n in names]
        axes[0, 0].bar(names, rewards_mean, yerr=rewards_std, capsize=5, alpha=0.7, color=bar_colors)
        axes[0, 0].set_title("Average Episode Reward", fontsize=SUBPLOT_TITLE_FONTSIZE)
        axes[0, 0].set_ylabel("Reward", fontsize=AXIS_LABEL_FONTSIZE)

        final_mean = [comp["summary"][n]["mean_final_cognitive_metric"] for n in names]
        final_std = [comp["summary"][n]["std_final_cognitive_metric"] for n in names]
        axes[0, 1].bar(names, final_mean, yerr=final_std, capsize=5, alpha=0.7, color=bar_colors)
        axes[0, 1].set_title(f"Final {self.cognitive_metric_display}", fontsize=SUBPLOT_TITLE_FONTSIZE)
        axes[0, 1].set_ylabel(self.cognitive_metric_display, fontsize=AXIS_LABEL_FONTSIZE)

        lengths_mean = [comp["summary"][n]["mean_episode_length"] for n in names]
        lengths_std = [comp["summary"][n]["std_episode_length"] for n in names]
        axes[1, 0].bar(names, lengths_mean, yerr=lengths_std, capsize=5, alpha=0.7, color=bar_colors)
        axes[1, 0].set_title("Episode Length", fontsize=SUBPLOT_TITLE_FONTSIZE)
        axes[1, 0].set_ylabel("Steps per Episode", fontsize=AXIS_LABEL_FONTSIZE)

        early_rates = [comp["summary"][n]["early_termination_rate"] for n in names]
        axes[1, 1].bar(names, early_rates, alpha=0.7, color=bar_colors)
        axes[1, 1].set_title("Early Termination Rate", fontsize=SUBPLOT_TITLE_FONTSIZE)
        axes[1, 1].set_ylabel("Share of Episodes", fontsize=AXIS_LABEL_FONTSIZE)

        for ax in axes.flat:
            ax.set_xlabel("Policy", fontsize=AXIS_LABEL_FONTSIZE)
            ax.tick_params(axis="x", rotation=45, labelsize=TICK_LABEL_FONTSIZE)
            ax.tick_params(axis="y", labelsize=TICK_LABEL_FONTSIZE)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(outdir / "performance_comparison.png", dpi=300, bbox_inches="tight")
        plt.close()

    def _create_cognitive_metric_plot(self, comp: Dict[str, Any], outdir: Path, comparison_type: str) -> None:
        outdir.mkdir(parents=True, exist_ok=True)
        if "summary" not in comp or not comp["summary"]:
            return
        fig, ax = plt.subplots(figsize=(12, 6))
        # Consistent color scheme across scripts
        color_map = self._policy_color_map()
        ts_data = comp.get("time_series", {})
        names = ts_data.get("names", [])
        for name in names:
            series = ts_data.get("means", {}).get(name)
            if series is None or len(series) == 0 or not np.any(~np.isnan(series)):
                continue
            x = np.arange(len(series))
            line, = ax.plot(x, series, label=name, color=color_map.get(name), linewidth=2.0)
            color = line.get_color()

            ci_lower = ts_data.get("ci_lower", {}).get(name)
            ci_upper = ts_data.get("ci_upper", {}).get(name)
            if (
                ci_lower is not None
                and ci_upper is not None
                and np.any(~np.isnan(ci_lower))
                and np.any(~np.isnan(ci_upper))
            ):
                ax.fill_between(
                    x,
                    ci_lower,
                    ci_upper,
                    alpha=0.2,
                    color=color,
                )

        ax.set_title(
            f"{self.cognitive_metric_display} Trajectory (Population Average)",
            fontsize=PLOT_TITLE_FONTSIZE,
            fontweight="bold",
            pad=5
        )
        ax.set_xlabel("Time Step", fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_ylabel(self.cognitive_metric_display, fontsize=AXIS_LABEL_FONTSIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONTSIZE)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(outdir / "cognitive_metric_progression.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


    def _create_individual_patient_plots(
        self,
        comp: Dict[str, Any],
        outdir: Path,
        comparison_type: str,
        num_cases: int = 5,
    ) -> None:
        if num_cases <= 0:
            return
        ts_data = comp.get("time_series", {})
        names = [n for n in ts_data.get("names", []) if n in self.policies]
        if not names:
            return

        patient_dir = outdir / "individual_patients"
        patient_dir.mkdir(parents=True, exist_ok=True)
        color_map = self._policy_color_map()
        rng_seed = self._last_seed if self._last_seed is not None else 0
        rng = np.random.default_rng(rng_seed)

        # Enable MC dropout for per-patient uncertainty (only for these runs)
        prev_mc = self._mc_samples_runtime
        # Default to 50 samples; adjust here if needed
        self._mc_samples_runtime = 50
        for case_idx in range(num_cases):
            condition = self._sample_initial_condition(rng)
            initial_state = condition["state"]
            base_context = self._clone_initial_context(condition["context"])
            patient_series: Dict[str, np.ndarray] = {}
            patient_ci: Dict[str, Dict[str, np.ndarray]] = {}

            for name in names:
                env = self._create_env()
                traj = self.run_episode(
                    env,
                    name,
                    initial_state,
                    deterministic=True,
                    initial_context=self._clone_initial_context(base_context),
                )
                patient_series[name] = np.array(traj.get("cognitive_metric_values", []), dtype=float)
                # Extract per-step MC CI if available from env info captured during the episode
                infos = traj.get("info", [])
                lower_key = f"{self.cognitive_metric.lower()}_ci_lower"
                upper_key = f"{self.cognitive_metric.lower()}_ci_upper"
                lowers: List[float] = []
                uppers: List[float] = []
                for step_info in infos:
                    if isinstance(step_info, dict) and lower_key in step_info and upper_key in step_info:
                        lowers.append(float(step_info[lower_key]))
                        uppers.append(float(step_info[upper_key]))
                if lowers and uppers:
                    patient_ci[name] = {
                        "lower": np.array(lowers, dtype=float),
                        "upper": np.array(uppers, dtype=float),
                    }

            fig, ax = plt.subplots(figsize=(12, 6))
            for name in names:
                series = patient_series.get(name)
                if series is None or len(series) == 0 or not np.any(~np.isnan(series)):
                    continue
                color = color_map.get(name)
                # Prefer per-patient MC-dropout bands if available; otherwise fallback to cohort CI aligned
                if name in patient_ci:
                    lower = patient_ci[name]["lower"]
                    upper = patient_ci[name]["upper"]
                    max_len = min(len(lower), len(upper), len(series))
                    if max_len > 0:
                        # MC bands correspond to post-action states; shift to start at step 1
                        x_ci = np.arange(1, max_len + 1)
                        ax.fill_between(
                            x_ci,
                            lower[:max_len],
                            upper[:max_len],
                            color=color,
                            alpha=0.15,
                        )
                else:
                    # Fallback: align population CI to this patient's baseline
                    ci_lower = ts_data.get("ci_lower", {}).get(name)
                    ci_upper = ts_data.get("ci_upper", {}).get(name)
                    pop_mean = ts_data.get("means", {}).get(name)
                    offset = 0.0
                    if pop_mean is not None and len(pop_mean) > 0 and len(series) > 0:
                        try:
                            offset = float(series[0] - pop_mean[0])
                        except Exception as e:
                            raise ValueError(f"Failed to calculate offset for patient plot (series={series[:3] if len(series) > 0 else 'empty'}, pop_mean={pop_mean[:3] if len(pop_mean) > 0 else 'empty'}): {e}") from e
                    if ci_lower is not None and ci_upper is not None:
                        ci_lower_arr = np.asarray(ci_lower, dtype=float)
                        ci_upper_arr = np.asarray(ci_upper, dtype=float)
                        max_len = min(len(ci_lower_arr), len(ci_upper_arr), len(series))
                        if max_len > 0:
                            x_ci = np.arange(max_len)
                            lower = ci_lower_arr[:max_len] + offset
                            upper = ci_upper_arr[:max_len] + offset
                            valid = np.logical_and(~np.isnan(lower), ~np.isnan(upper))
                            if np.any(valid):
                                ax.fill_between(
                                    x_ci,
                                    lower,
                                    upper,
                                    color=color,
                                    alpha=0.1,
                                )
                x = np.arange(len(series))
                ax.plot(x, series, color=color, linewidth=2.0, label=name)

            ax.set_title(
                f"{self.cognitive_metric_display} Trajectory (Simulated Patient {case_idx + 1})",
                fontsize=PLOT_TITLE_FONTSIZE,
                fontweight="bold",
                pad=5
            )
            ax.set_xlabel("Time Step", fontsize=AXIS_LABEL_FONTSIZE)
            ax.set_ylabel(self.cognitive_metric_display, fontsize=AXIS_LABEL_FONTSIZE)
            ax.tick_params(axis="both", labelsize=TICK_LABEL_FONTSIZE)
            # legend = ax.legend(title="Policy", fontsize=LEGEND_FONTSIZE)
            # if legend is not None and legend.get_title() is not None:
            #     legend.get_title().set_fontsize(AXIS_LABEL_FONTSIZE)
            ax.grid(True, alpha=0.2)
            # fig.tight_layout()
            fig.savefig(
                patient_dir / f"cognitive_metric_patient_{case_idx + 1:02d}.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.close(fig)
        # Restore default MC setting
        self._mc_samples_runtime = prev_mc

    def _create_action_heatmap(self, comp: Dict[str, Any], outdir: Path, comparison_type: str) -> None:
        outdir.mkdir(parents=True, exist_ok=True)
        if "action_analysis" not in comp or not comp["action_analysis"]:
            return
        names = list(comp["action_analysis"].keys())
        data = []
        for n in names:
            row = [comp["action_analysis"][n]["action_frequencies"].get(a, 0.0) for a in self.action_names]
            data.append(row)
        action_labels = [self._format_action_label(a) for a in self.action_names]
        width = max(12, len(self.action_names) * 0.7)
        height = max(4, len(names) * 0.7)
        fig, ax = plt.subplots(figsize=(width, height))
        sns.heatmap(
            data,
            xticklabels=action_labels,
            yticklabels=names,
            annot=False,
            cmap="YlGnBu",
            ax=ax,
            cbar_kws={"label": "Action Frequency"},
        )
        comp_title = comp.get("metadata", {}).get("label_suffix")
        title = "Medication Selection Patterns"
        if comp_title:
            title = f"{title} ({comp_title})"
        ax.set_title(
            title,
            fontsize=PLOT_TITLE_FONTSIZE,
            fontweight="bold",
        )
        ax.set_xlabel("Action", fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_ylabel("Policy", fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_xticklabels(action_labels, rotation=45, ha="right", fontsize=TICK_LABEL_FONTSIZE - 1)
        ax.tick_params(axis="y", labelsize=TICK_LABEL_FONTSIZE)
        cbar = ax.collections[0].colorbar
        if cbar is not None:
            cbar.ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
            cbar.set_label("Action Frequency", fontsize=AXIS_LABEL_FONTSIZE)
        max_label_lines = max((label.count("\n") + 1 for label in action_labels), default=1)
        bottom_margin = min(0.45, 0.18 + 0.03 * max_label_lines)
        fig.subplots_adjust(left=0.12, right=0.98, top=0.9, bottom=bottom_margin)
        fig.savefig(outdir / "action_frequencies_heatmap.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    def _create_significance_plot(self, comp: Dict[str, Any], outdir: Path, comparison_type: str) -> None:
        outdir.mkdir(parents=True, exist_ok=True)
        # Simple placeholder: tabular CSV already includes p-values; no dedicated plot here
        # Kept to mirror the RL script structure for extensibility.
        return

    # -- Saving detailed results (CSV) --
    def _save_detailed_results(self, analysis: Dict[str, Any], output_dir: str) -> None:
        outdir = Path(output_dir)
        outdir.mkdir(parents=True, exist_ok=True)
        for comparison_type, comp in analysis.items():
            if comparison_type == "brain_reserve_analysis":
                continue
            comp_dir = outdir / comparison_type
            comp_dir.mkdir(parents=True, exist_ok=True)

            # Summary CSV (one row per policy)
            rows = []
            for name, s in comp.get("summary", {}).items():
                rows.append({"policy": name, **s})
            if rows:
                pd.DataFrame(rows).to_csv(comp_dir / "summary_statistics.csv", index=False)

            # If pairwise PPO vs Clinician differences were computed, save agreement matrix similar to original
            if comp.get("pairwise_action_differences"):
                agree = comp["pairwise_action_differences"]["action_agreement_by_medication"]
                pd.DataFrame({"action": list(agree.keys()), "agreement": list(agree.values())}).to_csv(
                    comp_dir / "action_agreement.csv", index=False
                )

            # Save episode-level results
            ep_rows = []
            for name in self.policies.keys():
                for idx, ep in enumerate(self.results[comparison_type]["trajectories"][name]):
                    ep_rows.append(
                        {
                            "policy": name,
                            "episode": idx,
                            "total_reward": ep["total_reward"],
                            "final_cognitive_metric": ep["final_cognitive_metric"],
                            "cognitive_metric_change": ep["cognitive_metric_change"],
                            "episode_length": ep["episode_length"],
                        }
                    )
            if ep_rows:
                pd.DataFrame(ep_rows).to_csv(comp_dir / "episode_results.csv", index=False)

            # Save pairwise statistical tests
            if comp.get("statistical_tests"):
                test_rows = []
                for pair, tests in comp["statistical_tests"].items():
                    for test_name, vals in tests.items():
                        row = {"pair": pair, "test": test_name, **vals}
                        test_rows.append(row)
                if test_rows:
                    pd.DataFrame(test_rows).to_csv(comp_dir / "pairwise_tests.csv", index=False)

            # Constraint violations and out-of-bounds (union across policies)
            viol_rows = []
            oob_rows = []
            for name in self.policies.keys():
                for idx, ep in enumerate(self.results[comparison_type]["trajectories"][name]):
                    for v in ep.get("constraint_violations", []):
                        viol_rows.append({"policy": name, "episode": idx, **v})
                    for ev in ep.get("out_of_bounds_events", []):
                        oob_rows.append({"policy": name, "episode": idx, **ev})
            if viol_rows:
                pd.DataFrame(viol_rows).to_csv(comp_dir / "constraint_violations.csv", index=False)
            if oob_rows:
                pd.DataFrame(oob_rows).to_csv(comp_dir / "out_of_bounds_events.csv", index=False)

    # -- Brain reserve analysis (generalized) --
    def analyze_brain_reserve_patterns(self, output_dir: Optional[str] = None) -> Dict[str, Any]:
        results: Dict[str, Any] = {}

        # Identify required indices
        try:
            wholebrain_idx = self.observation_names.index("WholeBrain")
            icv_idx = self.observation_names.index("ICV")
        except ValueError as e:
            raise ValueError("Brain reserve analysis requires 'WholeBrain' and 'ICV' in observation names, but one or both are missing.") from e

        # Core treatment indices (subset shown in heatmaps)
        treatment_targets = [
            "AD Treatment_active",
            "Antihypertensive_active",
            "Statin_active",
            "Diabetes Medication_active",
            "Antidepressant_active",
        ]
        available_treatments = [t for t in treatment_targets if t in self.action_names]
        treatment_indices = {t: self.action_names.index(t) for t in available_treatments}

        for comparison_type, comp_data in self.results.items():
            if not comp_data["episodes"]:
                continue

            # Initialize counters
            data: Dict[str, Dict[str, Dict[str, int]]] = {
                name: {cat: {t: 0 for t in available_treatments} | {"total_episodes": 0, "total_steps": 0} for cat in ["high", "mid", "low"]}
                for name in self.policies.keys()
            }

            # Accumulate counts
            num_eps = len(comp_data["episodes"])
            for ep_idx in range(num_eps):
                # Use first policy as source for initial obs
                first_name = list(self.policies.keys())[0]
                first_ep = comp_data["trajectories"][first_name][ep_idx]
                initial_obs = first_ep["observations"][0]
                icv = initial_obs[icv_idx]
                if icv == 0:
                    continue
                ratio = initial_obs[wholebrain_idx] / icv
                category = "high" if ratio > 0.71 else ("mid" if ratio >= 0.67 else "low")

                for name in self.policies.keys():
                    ep = comp_data["trajectories"][name][ep_idx]
                    data[name][category]["total_episodes"] += 1
                    data[name][category]["total_steps"] += len(ep["actions"])
                    for act in ep["actions"]:
                        for t, t_idx in treatment_indices.items():
                            if act[t_idx] == 1:
                                data[name][category][t] += 1

            # Convert to per-step rates
            rates: Dict[str, Dict[str, Dict[str, float]]] = {name: {"high": {}, "mid": {}, "low": {}} for name in self.policies.keys()}
            for name in self.policies.keys():
                for cat in ["high", "mid", "low"]:
                    steps = data[name][cat]["total_steps"]
                    for t in available_treatments:
                        rates[name][cat][t] = (data[name][cat][t] / steps) if steps > 0 else 0.0

            results[comparison_type] = {
                "treatment_counts": data,
                "treatment_rates": rates,
                "available_treatments": available_treatments,
            }

            # Plot heatmaps (one figure per policy)
            self._create_brain_reserve_heatmaps(rates, available_treatments, output_dir, comparison_type)
            self._print_brain_reserve_summary(data, rates, available_treatments)

        return results

    def _create_brain_reserve_heatmaps(self, rates: Dict[str, Any], treatments: List[str], output_dir: Optional[str], heatmap_type: str) -> None:
        treatment_labels = {
            "AD Treatment_active": "AD Treatment",
            "Antihypertensive_active": "Blood Pressure Med",
            "Statin_active": "Cholesterol Med (Statin)",
            "Diabetes Medication_active": "Diabetes Med",
            "Antidepressant_active": "Anti-depressants",
        }
        categories = ["High\n(>0.71)", "Mid\n(0.67-0.71)", "Low\n(<0.67)"]
        category_keys = ["high", "mid", "low"]

        algs = list(rates.keys())
        def _slugify(text: Optional[str]) -> str:
            if not text:
                return "item"
            slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
            return slug or "item"

        heatmap_slug = _slugify(heatmap_type)
        # Remove "Deterministic" from comparison label
        comparison_label = heatmap_type.replace("_", " ").title() if heatmap_type else ""
        if "Deterministic" in comparison_label:
            comparison_label = ""

        save_root: Optional[Path] = None
        if output_dir:
            save_root = Path(output_dir)
            save_root.mkdir(parents=True, exist_ok=True)

        for name in algs:
            grid = [[rates[name][cat][t] for t in treatments] for cat in category_keys]
            # Increase figure dimensions for better readability
            fig_width = max(10.0, len(treatments) * 2.2)
            fig_height = max(7.0, len(categories) * 2.4)
            fig, ax = plt.subplots(figsize=(fig_width, fig_height))
            heatmap = sns.heatmap(
                grid,
                xticklabels=[treatment_labels.get(t, t) for t in treatments],
                yticklabels=categories,
                annot=True,
                fmt=".3f",
                cmap="YlOrRd",
                ax=ax,
                cbar_kws={"label": "Treatments per Step"},
            )

            title = f"{name} Brain Reserve Treatment Patterns"
            if heatmap_slug != "brain_reserve_analysis" and comparison_label:
                title = f"{title} — {comparison_label}"
            # Increased title padding and adjusted layout
            ax.set_title(title, fontsize=PLOT_TITLE_FONTSIZE, fontweight="bold", pad=15)
            ax.set_xlabel("Medication", fontsize=AXIS_LABEL_FONTSIZE)
            ax.set_ylabel("Brain Reserve Category", fontsize=AXIS_LABEL_FONTSIZE)
            x_tick_labels = [treatment_labels.get(t, t) for t in treatments]
            ax.set_xticklabels(
                x_tick_labels,
                rotation=32,
                ha="right",
                rotation_mode="anchor",
                fontsize=TICK_LABEL_FONTSIZE - 1,
            )
            ax.set_yticklabels(
                categories,
                rotation=0,
                fontsize=TICK_LABEL_FONTSIZE,
                va="center",
            )
            ax.tick_params(axis="x", labelsize=TICK_LABEL_FONTSIZE)
            ax.tick_params(axis="y", labelsize=TICK_LABEL_FONTSIZE)

            cbar = heatmap.collections[0].colorbar if heatmap.collections else None
            if cbar is not None:
                cbar.ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
                cbar.set_label("Treatments per Step", fontsize=AXIS_LABEL_FONTSIZE)

            # Adjust layout to provide more space for labels
            fig.subplots_adjust(left=0.28, right=0.96, top=0.88, bottom=0.3)

            if save_root:
                policy_slug = _slugify(name)
                fname = f"brain_reserve_heatmap_{policy_slug}_{heatmap_slug}.png"
                fig.savefig(save_root / fname, dpi=300, bbox_inches="tight")

            plt.close(fig)

    def _print_brain_reserve_summary(self, counts: Dict[str, Any], rates: Dict[str, Any], treatments: List[str]) -> None:
        print("\n" + "=" * 80)
        print("BRAIN RESERVE TREATMENT PATTERN ANALYSIS - ALL POLICIES")
        print("=" * 80)
        algs = list(counts.keys())
        print("\nEpisode and Step Distribution by Brain Reserve Category:")
        for name in algs:
            print(f"\n{name}:")
            for cat, cat_name in zip(["high", "mid", "low"], ["High Reserve (>0.71)", "Mid Reserve (0.67-0.71)", "Low Reserve (<0.67)"]):
                ep = counts[name][cat]["total_episodes"]
                steps = counts[name][cat]["total_steps"]
                avg = steps / ep if ep > 0 else 0.0
                print(f"  {cat_name}: {ep} episodes, {steps} steps (avg: {avg:.1f} steps/episode)")

        print("\nTreatment Rates (treatments per step) by Brain Reserve Category:")
        for t in treatments:
            print(f"\n{t}:")
            header = "  Category          " + " ".join([f"{n:>12}" for n in algs])
            print(header)
            print("  " + "-" * (18 + 13 * len(algs)))
            for cat, cat_short in zip(["high", "mid", "low"], ["High Reserve   ", "Mid Reserve    ", "Low Reserve    "]):
                row = f"  {cat_short}   " + " ".join([f"{rates[n][cat][t]:11.3f}" for n in algs])
                print(row)
