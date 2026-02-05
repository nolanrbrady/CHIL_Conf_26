"""
Shared runner for ALPACA reinforcement-learning agents.

This module centralizes the train/evaluate pipeline that PPO, A2C, SAC, and
future algorithms rely on. Each agent defines an `AgentSpec` in its script
with the exact hyperparameters to use (kept in code per AGENTS.md guidance),
then hands that spec to `RLExperimentRunner` to execute the workflow:

1. Environment analysis / quick sanity checks
2. Random-policy baseline evaluation
3. Training with Stable-Baselines3
4. Evaluation of the trained model vs. the baseline
5. Artifact + CSV export
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Type

import numpy as np

USE_FAKE_SB3 = os.environ.get("ALPACA_FAKE_SB3") == "1"

if USE_FAKE_SB3:

    class BaseAlgorithm:  # type: ignore
        """Lightweight stand-in for SB3 BaseAlgorithm when running tests."""

        pass

    class BaseCallback:  # type: ignore
        def __init__(self, *args, **kwargs):
            pass

    class CallbackList(list):  # type: ignore
        def __init__(self, callbacks):
            super().__init__(callbacks)

    class EvalCallback(BaseCallback):  # type: ignore
        def __init__(self, *args, **kwargs):
            super().__init__()

    def check_env(env):  # type: ignore
        return None

else:
    from stable_baselines3.common.base_class import BaseAlgorithm
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback
    from stable_baselines3.common.env_checker import check_env

try:
    from .utils import (
        TrainingMonitorCallback,
        VecNormalize,
        configure_model_logger,
        evaluate_random_policy_common,
        evaluate_trained_model_common,
        make_vec_envs,
        print_env_overview,
    )
except Exception:
    utils_path = Path(__file__).resolve().parent / "utils.py"
    spec = importlib.util.spec_from_file_location("reinforcement_learning_utils", utils_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load reinforcement_learning/utils.py from {utils_path}")
    utils_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils_module)
    TrainingMonitorCallback = utils_module.TrainingMonitorCallback
    VecNormalize = utils_module.VecNormalize
    configure_model_logger = utils_module.configure_model_logger
    evaluate_random_policy_common = utils_module.evaluate_random_policy_common
    evaluate_trained_model_common = utils_module.evaluate_trained_model_common
    make_vec_envs = utils_module.make_vec_envs
    print_env_overview = utils_module.print_env_overview


EnvFactory = Callable[[], Any]


@dataclass
class VecEnvConfig:
    """Configuration for vectorized environments."""

    n_envs: int
    norm_obs: bool = True
    norm_reward: bool = False
    clip_obs: float = 10.0
    gamma: float = 0.99


@dataclass
class EvalSchedule:
    """Parameters for EvalCallback scheduling."""

    eval_freq: int
    n_eval_episodes: int
    deterministic: bool = True
    render: bool = False


@dataclass
class EnvAnalysisConfig:
    """Behavior for the environment sanity-check stage."""

    title: str
    target_feature: str
    run_check_env: bool = True


@dataclass
class AgentSpec:
    """All knobs for reproducing a given RL agent training run."""

    name: str
    algorithm_cls: Type[BaseAlgorithm]
    policy: str
    model_dir_prefix: str
    tensorboard_prefix: str
    train_env_factory: EnvFactory
    eval_env_factory: EnvFactory
    vec_env_config: VecEnvConfig
    eval_vec_env_config: Optional[VecEnvConfig]
    total_timesteps: int
    training_hyperparams: Dict[str, Any]
    eval_schedule: EvalSchedule
    random_baseline_episodes: int
    evaluation_episodes: int
    target_feature: str
    collect_action_stats: bool = False
    action_stats_handler: Optional[Callable[[Sequence[Any]], None]] = None
    monitor_callback_cls: Type[TrainingMonitorCallback] = TrainingMonitorCallback
    monitor_callback_kwargs: Dict[str, Any] = field(default_factory=dict)
    extra_callbacks_factory: Optional[Callable[[BaseAlgorithm], Sequence[BaseCallback]]] = None
    analysis_config: Optional[EnvAnalysisConfig] = None
    analysis_env_factory: Optional[EnvFactory] = None
    random_policy_env_factory: Optional[EnvFactory] = None

    def __post_init__(self):
        if self.random_policy_env_factory is None:
            self.random_policy_env_factory = self.eval_env_factory
        if self.eval_vec_env_config is None:
            self.eval_vec_env_config = VecEnvConfig(
                n_envs=1,
                norm_obs=self.vec_env_config.norm_obs,
                norm_reward=self.vec_env_config.norm_reward,
                clip_obs=self.vec_env_config.clip_obs,
                gamma=self.vec_env_config.gamma,
            )
        if self.analysis_config is None:
            self.analysis_config = EnvAnalysisConfig(
                title=f"{self.name} ALPACA ENVIRONMENT ANALYSIS",
                target_feature=self.target_feature,
            )


@dataclass
class TrainingArtifacts:
    model: BaseAlgorithm
    vec_env: Any
    model_dir: str
    monitor_callback: TrainingMonitorCallback
    timestamp: str


class RLExperimentRunner:
    """High-level orchestrator for RL training/evaluation runs."""

    def __init__(self, spec: AgentSpec):
        self.spec = spec

    def run(self) -> bool:
        print(f"{self.spec.name} Benchmark for ALPACA Environment")
        print("=" * 80)

        self._analyze_environment()
        random_baseline = self._evaluate_random_policy()
        artifacts = self._train_agent()
        self._evaluate_and_save(artifacts, random_baseline)
        return True

    # ----- Pipeline stages -----

    def _analyze_environment(self) -> None:
        cfg = self.spec.analysis_config
        if cfg is None:
            return
        env_factory = self.spec.analysis_env_factory or self.spec.eval_env_factory
        env = env_factory()
        try:
            print_env_overview(
                env,
                title=cfg.title,
                target_feature=cfg.target_feature,
            )
            if cfg.run_check_env:
                try:
                    check_env(env)
                    print("\nEnvironment passes Gym compatibility checks")
                except Exception as err:  # pragma: no cover - safety logging
                    print(f"\nEnvironment compatibility warning: {err}")
        finally:
            env.close()

    def _evaluate_random_policy(self) -> Dict[str, Any]:
        print("=" * 80)
        print("EVALUATING RANDOM POLICY BASELINE")
        print("=" * 80)
        env_factory = self.spec.random_policy_env_factory or self.spec.eval_env_factory
        return evaluate_random_policy_common(
            env_factory,
            n_episodes=self.spec.random_baseline_episodes,
            target_feature=self.spec.target_feature,
        )

    def _train_agent(self) -> TrainingArtifacts:
        print("=" * 80)
        print(f"{self.spec.name.upper()} TRAINING ON ALPACA ENVIRONMENT")
        print("=" * 80)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_dir = f"{self.spec.model_dir_prefix}_{timestamp}"
        os.makedirs(model_dir, exist_ok=True)

        tensorboard_dir = f"{self.spec.tensorboard_prefix}_{timestamp}"
        tb_parent = os.path.dirname(tensorboard_dir)
        os.makedirs(tb_parent if tb_parent else ".", exist_ok=True)

        train_cfg = self.spec.vec_env_config
        make_train_env = lambda: self.spec.train_env_factory()
        vec_env = make_vec_envs(
            make_train_env,
            n_envs=train_cfg.n_envs,
            norm_obs=train_cfg.norm_obs,
            norm_reward=train_cfg.norm_reward,
            clip_obs=train_cfg.clip_obs,
            gamma=train_cfg.gamma,
        )

        eval_cfg = self.spec.eval_vec_env_config
        make_eval_env = lambda: self.spec.eval_env_factory()
        eval_env = make_vec_envs(
            make_eval_env,
            n_envs=eval_cfg.n_envs,
            norm_obs=eval_cfg.norm_obs,
            norm_reward=eval_cfg.norm_reward,
            clip_obs=eval_cfg.clip_obs,
            gamma=eval_cfg.gamma,
        )

        model = self.spec.algorithm_cls(
            self.spec.policy,
            vec_env,
            tensorboard_log=tensorboard_dir,
            **self.spec.training_hyperparams,
        )

        configure_model_logger(model, f"{model_dir}/logs/")

        monitor_cb = self.spec.monitor_callback_cls(
            verbose=1,
            **self.spec.monitor_callback_kwargs,
        )
        eval_cfg_schedule = self.spec.eval_schedule
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=f"{model_dir}/best_model/",
            log_path=f"{model_dir}/eval_logs/",
            eval_freq=eval_cfg_schedule.eval_freq,
            deterministic=eval_cfg_schedule.deterministic,
            render=eval_cfg_schedule.render,
            verbose=1,
            n_eval_episodes=eval_cfg_schedule.n_eval_episodes,
        )

        callbacks: Sequence[BaseCallback] = [monitor_cb, eval_callback]
        if self.spec.extra_callbacks_factory is not None:
            callbacks = [
                *callbacks,
                *self.spec.extra_callbacks_factory(model),
            ]

        print("\nStarting training...")
        print(f"Monitor training progress with: tensorboard --logdir {os.path.dirname(tensorboard_dir)}")

        try:
            model.learn(
                total_timesteps=self.spec.total_timesteps,
                callback=CallbackList(callbacks),
                progress_bar=True,
            )
        except Exception:
            self._maybe_save_loss_history(monitor_cb, model_dir)
            raise

        model.save(f"{model_dir}/final_model")
        vec_env.save(f"{model_dir}/vec_normalize.pkl")

        eval_env.close()

        print("\nTraining completed successfully!")
        if monitor_cb.episode_rewards:
            print("\nTraining Summary:")
            print(f"  Total Episodes: {monitor_cb.episode_count}")
            print(f"  Best Mean Reward: {monitor_cb.best_mean_reward:.4f}")
            recent_rewards = monitor_cb.episode_rewards[-100:]
            final_mean = float(sum(recent_rewards) / len(recent_rewards))
            mean_length = float(sum(monitor_cb.episode_lengths) / len(monitor_cb.episode_lengths))
            print(f"  Final Mean Reward (last 100): {final_mean:.4f}")
            print(f"  Mean Episode Length: {mean_length:.2f}")
        self._maybe_save_loss_history(monitor_cb, model_dir)

        return TrainingArtifacts(
            model=model,
            vec_env=vec_env,
            model_dir=model_dir,
            monitor_callback=monitor_cb,
            timestamp=timestamp,
        )

    def _evaluate_and_save(self, artifacts: TrainingArtifacts, random_baseline: Dict[str, Any]) -> None:
        print("=" * 80)
        print(f"EVALUATING TRAINED {self.spec.name.upper()} MODEL")
        print("=" * 80)

        vec_norm_path = os.path.join(artifacts.model_dir, "vec_normalize.pkl")
        if not os.path.exists(vec_norm_path):
            raise FileNotFoundError(
                f"Missing VecNormalize statistics at {vec_norm_path}. "
                "Cannot evaluate agent without normalization state."
            )

        eval_cfg = self.spec.eval_vec_env_config
        if eval_cfg.n_envs != 1:
            raise ValueError(
                f"Evaluation VecEnv must use n_envs=1 to avoid mixing episodes (got {eval_cfg.n_envs})."
            )
        make_eval_env = lambda: self.spec.eval_env_factory()
        base_eval_vec_env = make_vec_envs(
            make_eval_env,
            n_envs=eval_cfg.n_envs,
            norm_obs=eval_cfg.norm_obs,
            norm_reward=eval_cfg.norm_reward,
            clip_obs=eval_cfg.clip_obs,
            gamma=eval_cfg.gamma,
            use_vec_normalize=False,
        )
        eval_vec_env = VecNormalize.load(vec_norm_path, base_eval_vec_env)
        eval_vec_env.training = False
        eval_vec_env.norm_reward = False

        episode_rewards, medical_outcomes, stats, action_statistics = evaluate_trained_model_common(
            artifacts.model,
            eval_vec_env,
            make_eval_env,
            random_baseline,
            self.spec.evaluation_episodes,
            target_feature=self.spec.target_feature,
            collect_action_stats=self.spec.collect_action_stats,
        )

        mean_reward = stats["mean_reward"]
        std_reward = stats["std_reward"]
        change_key = f"{self.spec.target_feature.lower()}_change"
        mean_change = None
        if medical_outcomes and change_key in medical_outcomes[0]:
            mean_change = float(np.mean([o[change_key] for o in medical_outcomes]))

        print(f"\nEvaluation Results ({self.spec.evaluation_episodes} episodes):")
        print(f"  Mean Reward: {mean_reward:.4f} ± {std_reward:.4f}")
        print(f"  Reward Range: [{min(episode_rewards):.4f}, {max(episode_rewards):.4f}]")
        if mean_change is not None:
            print(f"  Mean {self.spec.target_feature} Change: {mean_change:.4f}")

        if self.spec.collect_action_stats and action_statistics:
            if self.spec.action_stats_handler is not None:
                self.spec.action_stats_handler(action_statistics)
            else:
                action_array = np.array(action_statistics)
                mean_usage = action_array.mean(axis=0)
                print("\nAction Analysis (Binary Usage Rates):")
                print(f"  Frequently used actions (>50% of time): {np.sum(mean_usage > 0.5)}")
                print(f"  Rarely used actions (<10% of time): {np.sum(mean_usage < 0.1)}")
                preview = np.array2string(mean_usage[: min(5, len(mean_usage))], precision=3)
                print(f"  Mean action usage rates (first 5): {preview}")

        print("\nComparison vs Random Baseline:")
        print(f"  Random Policy Mean: {random_baseline['mean_reward']:.4f} ± {random_baseline['std_reward']:.4f}")
        print(f"  Trained Model Mean: {mean_reward:.4f} ± {std_reward:.4f}")
        print(f"  Absolute Improvement: {stats['improvement']:+.4f}")
        print(f"  Percent Improvement: {stats['percent_improvement']:+.2f}%")
        print(f"  Statistical Significance: {'Yes' if stats['significant'] else 'No'} (p={stats['p_value']:.4f})")
        print(f"  Performance Assessment: {stats['performance_level']}")
        print(f"  Summary: {stats['assessment']}")

        self._save_results(artifacts.model_dir, medical_outcomes, random_baseline, stats)
        eval_vec_env.close()
        artifacts.vec_env.close()

    def _maybe_save_loss_history(self, monitor_cb: TrainingMonitorCallback, model_dir: str) -> None:
        history = getattr(monitor_cb, "loss_history", None)
        if not history:
            return
        has_values = any(len(vals) > 0 for vals in history.values())
        if not has_values:
            return
        import pandas as pd

        path = f"{model_dir}/training_losses.csv"
        os.makedirs(model_dir, exist_ok=True)
        ragged_safe_history = {k: pd.Series(v) for k, v in history.items()}
        pd.DataFrame(ragged_safe_history).to_csv(path, index=False)
        print(f"Training loss history saved to: {path}")

    def _save_results(self, model_dir: str, medical_outcomes, random_baseline, comparison_stats) -> None:
        import pandas as pd

        os.makedirs(model_dir, exist_ok=True)
        pd.DataFrame(medical_outcomes).to_csv(f"{model_dir}/evaluation_results.csv", index=False)
        pd.DataFrame(random_baseline["medical_outcomes"]).to_csv(f"{model_dir}/random_baseline_results.csv", index=False)
        pd.DataFrame([comparison_stats]).to_csv(f"{model_dir}/performance_comparison.csv", index=False)
