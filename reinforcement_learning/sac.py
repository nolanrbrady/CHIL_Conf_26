#!/usr/bin/env python3
"""
SAC Benchmark for ALPACA Environment (Stable Variant)
=====================================================

This configuration adapts Soft Actor-Critic to the MultiBinary ALPACA action
space via a custom wrapper and loss-monitoring callback, then routes through
the shared RLExperimentRunner.
"""

import os
import sys
import traceback
import warnings

import numpy as np
import torch
import gymnasium as gym
from gymnasium.spaces import Box
from stable_baselines3 import SAC

warnings.filterwarnings('ignore')

# Allow running as a script (python sac.py)
if __package__ is None or __package__ == "":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.append(current_dir)

try:
    from .agent_runner import (
        AgentSpec,
        EnvAnalysisConfig,
        EvalSchedule,
        RLExperimentRunner,
        VecEnvConfig,
    )
    from .utils import TrainingMonitorCallback, create_alpaca_env
except ImportError:  # pragma: no cover
    from agent_runner import AgentSpec, EnvAnalysisConfig, EvalSchedule, RLExperimentRunner, VecEnvConfig
    from utils import TrainingMonitorCallback, create_alpaca_env


class MultiBinaryToBoxWrapper(gym.Wrapper):
    """
    Convert MultiBinary action space to Box[-1, 1]^n for SAC compatibility.

    The wrapper keeps a smoothed version of the previous action, thresholds the
    continuous outputs, and records running statistics for monitoring.
    """

    def __init__(self, env, threshold=0.5, smoothing_factor=0.1):
        super().__init__(env)
        n_actions = env.action_space.n
        self.action_space = Box(low=-1.0, high=1.0, shape=(n_actions,), dtype=np.float32)
        self.threshold = threshold
        self.smoothing_factor = smoothing_factor
        self.prev_action = None
        self.action_stats = {'mean': 0.5, 'std': 0.1, 'count': 0}

    def step(self, action):
        action = np.clip(action, -5.0, 5.0)
        normalized_action = (np.tanh(action) + 1.0) / 2.0
        if self.prev_action is not None and self.smoothing_factor > 0:
            normalized_action = (1 - self.smoothing_factor) * normalized_action + self.smoothing_factor * self.prev_action
        self._update_action_stats(normalized_action)
        discrete_action = (normalized_action > self.threshold).astype(int)
        self.prev_action = normalized_action.copy()
        return self.env.step(discrete_action)

    def reset(self, **kwargs):
        self.prev_action = None
        return self.env.reset(**kwargs)

    def _update_action_stats(self, action):
        self.action_stats['count'] += 1
        alpha = 1.0 / min(self.action_stats['count'], 1000)
        self.action_stats['mean'] = (1 - alpha) * self.action_stats['mean'] + alpha * np.mean(action)
        self.action_stats['std'] = (1 - alpha) * self.action_stats['std'] + alpha * np.std(action)


class LossMonitoringCallback(TrainingMonitorCallback):
    """Monitor SAC losses for explosions/instability."""

    def __init__(self, verbose=0, loss_threshold=1e4):
        super().__init__(verbose)
        self.loss_threshold = loss_threshold
        self.loss_history = {'actor_loss': [], 'critic_loss': [], 'ent_coef': []}
        self.unstable_training = False

    def _on_step(self) -> bool:
        if hasattr(self.model, 'logger') and hasattr(self.model.logger, 'name_to_value'):
            log_dict = self.model.logger.name_to_value
            actor_loss = log_dict.get('train/actor_loss')
            critic_loss = log_dict.get('train/critic_loss')
            ent_coef = log_dict.get('train/ent_coef')

            if actor_loss is not None:
                self.loss_history['actor_loss'].append(float(actor_loss))
                if abs(float(actor_loss)) > self.loss_threshold:
                    print(f" WARNING: Actor loss exploding! Value: {actor_loss:.2e}")
                    self.unstable_training = True
            if critic_loss is not None:
                self.loss_history['critic_loss'].append(float(critic_loss))
                if abs(float(critic_loss)) > self.loss_threshold:
                    print(f" WARNING: Critic loss exploding! Value: {critic_loss:.2e}")
                    self.unstable_training = True
            if ent_coef is not None:
                self.loss_history['ent_coef'].append(float(ent_coef))

            if self.num_timesteps % 1000 == 0 and self.loss_history['actor_loss']:
                recent_actor = np.mean(self.loss_history['actor_loss'][-10:])
                recent_critic = np.mean(self.loss_history['critic_loss'][-10:]) if self.loss_history['critic_loss'] else 0
                recent_ent = np.mean(self.loss_history['ent_coef'][-10:]) if self.loss_history['ent_coef'] else 0
                print(f"Step {self.num_timesteps}: Actor Loss: {recent_actor:.4f}, Critic Loss: {recent_critic:.4f}, Ent Coef: {recent_ent:.6f}")

        cont = super()._on_step()
        if self.unstable_training:
            print("   Training instability detected - consider early stopping")
        if (
            self.unstable_training
            and len(self.loss_history['actor_loss']) > 100
            and np.mean(self.loss_history['actor_loss'][-50:]) > self.loss_threshold
        ):
            print(" Stopping training due to persistent loss explosion")
            return False
        return cont


def create_env_for_sac():
    return create_alpaca_env(
        reward_metric=None,
        cohort_type='impaired',
        wrapper=MultiBinaryToBoxWrapper,
        wrapper_kwargs={'threshold': 0.5, 'smoothing_factor': 0.05},
    )


def sac_action_stats_handler(action_statistics):
    action_array = np.array(action_statistics)
    mean_action_per_dim = np.mean(action_array, axis=0)
    print("\nAction Analysis (Continuous Values):")
    print(f"  Action dimensions with high activation (>0.7): {np.sum(mean_action_per_dim > 0.7)}")
    print(f"  Action dimensions with low activation (<0.3): {np.sum(mean_action_per_dim < 0.3)}")
    preview = np.array2string(mean_action_per_dim[: min(5, len(mean_action_per_dim))], precision=3)
    print(f"  Mean action values (first 5): {preview}")


# ----- Hyperparameters -----

SAC_TOTAL_TIMESTEPS = 500_000
SAC_BATCH_SIZE = 64
SAC_BUFFER_SIZE = 30_000
SAC_TRAINING_KWARGS = {
    'learning_rate': 5e-5,
    'buffer_size': SAC_BUFFER_SIZE,
    'batch_size': SAC_BATCH_SIZE,
    'tau': 0.02,
    'gamma': 0.99,
    'train_freq': 1,
    'gradient_steps': 1,
    'ent_coef': 0.005,
    'target_update_interval': 1,
    'learning_starts': max(SAC_BATCH_SIZE * 100, 10_000),
    'policy_kwargs': {
        'net_arch': [64, 64],
        'activation_fn': torch.nn.ReLU,
        'log_std_init': -4,
    },
    'verbose': 1,
    'seed': 42,
}


def make_sac_env():
    return create_env_for_sac()


def build_sac_spec() -> AgentSpec:
    vec_config = VecEnvConfig(n_envs=1, norm_obs=True, norm_reward=False, clip_obs=5.0, gamma=0.99)

    return AgentSpec(
        name="SAC (Soft Actor-Critic, Stable Variant)",
        algorithm_cls=SAC,
        policy="MlpPolicy",
        model_dir_prefix="sac_alpaca_stable",
        tensorboard_prefix="tensorboard/sac_stable",
        train_env_factory=make_sac_env,
        eval_env_factory=make_sac_env,
        analysis_env_factory=make_sac_env,
        total_timesteps=SAC_TOTAL_TIMESTEPS,
        training_hyperparams=SAC_TRAINING_KWARGS,
        vec_env_config=vec_config,
        eval_vec_env_config=vec_config,
        eval_schedule=EvalSchedule(
            eval_freq=max(10_000, SAC_BUFFER_SIZE // 10),
            n_eval_episodes=5,
        ),
        random_baseline_episodes=50,
        evaluation_episodes=50,
        target_feature='ADNI_MEM',
        collect_action_stats=True,
        action_stats_handler=sac_action_stats_handler,
        monitor_callback_cls=LossMonitoringCallback,
        monitor_callback_kwargs={'loss_threshold': 1e4},
        analysis_config=EnvAnalysisConfig(
            title="ALPACA ENVIRONMENT ANALYSIS (SAC with MultiBinary→Box)",
            target_feature='ADNI_MEM',
            run_check_env=True,
        ),
    )


def main() -> bool:
    try:
        print("SAC Benchmark for ALPACA Environment (Stable Version)")
        spec = build_sac_spec()
        runner = RLExperimentRunner(spec)
        runner.run()
        return True
    except Exception as exc:
        print(f"SAC Benchmark failed: {exc}")
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
