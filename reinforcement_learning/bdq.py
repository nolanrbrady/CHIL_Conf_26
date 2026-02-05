#!/usr/bin/env python3
"""
Branching Dueling Q-Network (BDQ) benchmark for the ALPACA environment.

This script mirrors the structure of the PPO/A2C entry points: all
hyperparameters are defined inline, wrapped into an ``AgentSpec``, and
executed via the shared ``RLExperimentRunner``.  The actual learning logic
and SB3-compatible adapter live in
:mod:`autoreg.reinforcement_learning.models.branching_dqn`.
"""

from __future__ import annotations

import os
import sys
import traceback
from typing import Dict

# Allow running as a script (python bdq.py)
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
    from .models.branching_dqn import BranchingDQNAlgorithm
    from .utils import create_alpaca_env
except ImportError:  # pragma: no cover - script execution fallback
    from agent_runner import AgentSpec, EnvAnalysisConfig, EvalSchedule, RLExperimentRunner, VecEnvConfig  # type: ignore
    from models.branching_dqn import BranchingDQNAlgorithm  # type: ignore
    from utils import create_alpaca_env  # type: ignore


# ---------------------------------------------------------------------------
# Environment helpers

def make_bdq_env():
    return create_alpaca_env(reward_metric='ADNI_MEM', cohort_type='impaired')


def make_bdq_analysis_env():
    return create_alpaca_env(reward_metric='ADNI_MEM', cohort_type='impaired')


BDQ_TOTAL_TIMESTEPS = 500_000
BDQ_TRAINING_KWARGS: Dict[str, object] = {
    'hidden_dims_common': [256, 256],
    'hidden_dims_action': [128],
    'hidden_dims_value': [128],
    'learning_rate': 5e-4,
    'gamma': 0.99,
    'buffer_size': 200_000,
    'tau': 0.005,
    'initial_eps': 1.0,
    'final_eps': 0.05,
    'exploration_fraction': 0.2,
    'use_double_q': True,
    'dueling': True,
    'aggregator': 'reduceLocalMean',
    'train_freq': 4,
    'batch_size': 256,
    'target_update_interval': 250,
}


def build_bdq_spec() -> AgentSpec:
    vec_config = VecEnvConfig(n_envs=1, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=0.99)
    eval_vec_config = VecEnvConfig(n_envs=1, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=0.99)

    return AgentSpec(
        name="BDQ (Branching Dueling Q-Network)",
        algorithm_cls=BranchingDQNAlgorithm,
        policy="CustomBDQPolicy",
        model_dir_prefix="bdq_alpaca",
        tensorboard_prefix="tensorboard/bdq",
        train_env_factory=make_bdq_env,
        eval_env_factory=make_bdq_env,
        analysis_env_factory=make_bdq_analysis_env,
        total_timesteps=BDQ_TOTAL_TIMESTEPS,
        training_hyperparams=BDQ_TRAINING_KWARGS,
        vec_env_config=vec_config,
        eval_vec_env_config=eval_vec_config,
        eval_schedule=EvalSchedule(
            eval_freq=5000,
            n_eval_episodes=5,
        ),
        random_baseline_episodes=30,
        evaluation_episodes=30,
        target_feature='ADNI_MEM',
        collect_action_stats=True,
        analysis_config=EnvAnalysisConfig(
            title="ALPACA ENVIRONMENT ANALYSIS (BDQ)",
            target_feature='ADNI_MEM',
            run_check_env=False,
        ),
    )


def main() -> bool:
    try:
        spec = build_bdq_spec()
        runner = RLExperimentRunner(spec)
        runner.run()
        return True
    except Exception as exc:  # pragma: no cover - CLI entrypoint
        print(f"BDQ Benchmark failed: {exc}")
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
