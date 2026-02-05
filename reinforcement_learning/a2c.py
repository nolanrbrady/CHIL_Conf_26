#!/usr/bin/env python3
"""
A2C Benchmark for ALPACA Environment
====================================

Advantage Actor-Critic (A2C) configuration that leverages the shared
RLExperimentRunner. Hyperparameters live entirely within this script so
experiments remain self-documenting.
"""

import os
import sys
import traceback

from stable_baselines3 import A2C

# Allow running as a script (python a2c.py)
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
except ImportError:  # pragma: no cover
    from agent_runner import AgentSpec, EnvAnalysisConfig, EvalSchedule, RLExperimentRunner, VecEnvConfig
    from utils import create_alpaca_env


# ----- Environment builders -----

def make_a2c_env():
    return create_alpaca_env(reward_metric='ADNI_MEM', cohort_type='impaired')


def make_a2c_analysis_env():
    return create_alpaca_env(reward_metric='ADNI_MEM', cohort_type='impaired')


# ----- Hyperparameters to tweak per experiment -----

A2C_EPISODE_LENGTH = 22
A2C_TOTAL_TIMESTEPS = 500_000
A2C_TRAINING_KWARGS = {
    'learning_rate': 7e-4,
    'n_steps': A2C_EPISODE_LENGTH,
    'gamma': 0.99,
    'gae_lambda': 1.0,
    'ent_coef': 0.01,
    'vf_coef': 0.25,
    'max_grad_norm': 0.5,
    'rms_prop_eps': 1e-5,
    'use_rms_prop': True,
    'policy_kwargs': {'net_arch': [dict(pi=[256, 256], vf=[256, 256])]},
    'verbose': 1,
    'seed': 42,
}


def build_a2c_spec() -> AgentSpec:
    vec_config = VecEnvConfig(n_envs=8, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=0.99)
    eval_vec_config = VecEnvConfig(n_envs=1, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=0.99)

    return AgentSpec(
        name="A2C (Advantage Actor-Critic)",
        algorithm_cls=A2C,
        policy="MlpPolicy",
        model_dir_prefix="a2c_alpaca",
        tensorboard_prefix="tensorboard/a2c",
        train_env_factory=make_a2c_env,
        eval_env_factory=make_a2c_env,
        analysis_env_factory=make_a2c_analysis_env,
        total_timesteps=A2C_TOTAL_TIMESTEPS,
        training_hyperparams=A2C_TRAINING_KWARGS,
        vec_env_config=vec_config,
        eval_vec_env_config=eval_vec_config,
        eval_schedule=EvalSchedule(
            eval_freq=max(1000, A2C_TRAINING_KWARGS['n_steps']),
            n_eval_episodes=10,
        ),
        random_baseline_episodes=50,
        evaluation_episodes=50,
        target_feature='ADNI_MEM',
        collect_action_stats=True,
        analysis_config=EnvAnalysisConfig(
            title="ALPACA ENVIRONMENT ANALYSIS (A2C)",
            target_feature='ADNI_MEM',
            run_check_env=True,
        ),
    )


def main() -> bool:
    try:
        print("A2C typically learns faster but may be less stable than PPO.")
        spec = build_a2c_spec()
        runner = RLExperimentRunner(spec)
        runner.run()
        return True
    except Exception as exc:
        print(f"A2C Benchmark failed: {exc}")
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
