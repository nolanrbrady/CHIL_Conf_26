#!/usr/bin/env python3
"""
PPO Benchmark for ALPACA Environment
====================================

This script defines the PPO hyperparameters in-code (per AGENTS.md guidance)
and hands them to the shared RLExperimentRunner for training + evaluation.
"""

import os
import sys
import traceback

from stable_baselines3 import PPO

# Allow running as a script (python ppo.py)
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
    from .utils import create_alpaca_env
except ImportError:  # pragma: no cover - script execution fallback
    from agent_runner import AgentSpec, EnvAnalysisConfig, EvalSchedule, RLExperimentRunner, VecEnvConfig
    from utils import create_alpaca_env


# ----- Environment builders -----

def make_ppo_env():
    return create_alpaca_env(reward_metric='ADNI_MEM', cohort_type='impaired')


# ----- Hyperparameters (edit here to run new experiments) -----

PPO_TOTAL_TIMESTEPS = 500_000
PPO_TRAINING_KWARGS = {
    'learning_rate': 3e-4,
    'n_steps': 2048,
    'batch_size': 64,
    'n_epochs': 10,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_range': 0.2,
    'ent_coef': 0.0,
    'vf_coef': 0.5,
    'max_grad_norm': 0.5,
    'policy_kwargs': {'net_arch': [dict(pi=[256, 256], vf=[256, 256])]},
    'verbose': 1,
    'seed': 42,
}


def build_ppo_spec() -> AgentSpec:
    vec_config = VecEnvConfig(n_envs=4, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=0.99)
    eval_vec_config = VecEnvConfig(n_envs=1, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=0.99)

    return AgentSpec(
        name="PPO (Proximal Policy Optimization)",
        algorithm_cls=PPO,
        policy="MlpPolicy",
        model_dir_prefix="ppo_alpaca",
        tensorboard_prefix="tensorboard/ppo",
        train_env_factory=make_ppo_env,
        eval_env_factory=make_ppo_env,
        analysis_env_factory=make_ppo_env,
        total_timesteps=PPO_TOTAL_TIMESTEPS,
        training_hyperparams=PPO_TRAINING_KWARGS,
        vec_env_config=vec_config,
        eval_vec_env_config=eval_vec_config,
        eval_schedule=EvalSchedule(
            eval_freq=max(1000, PPO_TRAINING_KWARGS['n_steps']),
            n_eval_episodes=10,
        ),
        random_baseline_episodes=50,
        evaluation_episodes=50,
        target_feature='ADNI_MEM',
        analysis_config=EnvAnalysisConfig(
            title="ALPACA ENVIRONMENT ANALYSIS",
            target_feature='ADNI_MEM',
            run_check_env=False,
        ),
    )


def main() -> bool:
    try:
        spec = build_ppo_spec()
        runner = RLExperimentRunner(spec)
        runner.run()
        return True
    except Exception as exc:
        print(f"PPO Benchmark failed: {exc}")
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
