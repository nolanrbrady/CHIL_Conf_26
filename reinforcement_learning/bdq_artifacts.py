from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch

try:
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
except Exception:  # pragma: no cover - SB3 optional during static analysis
    DummyVecEnv = None  # type: ignore
    VecNormalize = None  # type: ignore

try:  # pragma: no cover - supports both package/module execution
    from .models.branching_dqn import BDQAgent  # type: ignore
except Exception:  # pragma: no cover
    from models.branching_dqn import BDQAgent  # type: ignore


BDQ_MODEL_PREFIX = "bdq_alpaca_"


@dataclass
class BDQArtifacts:
    """Container for loaded BDQ inference components."""

    agent: BDQAgent
    normalizer: Optional[Any]
    model_dir: str
    checkpoint_path: str


def find_latest_bdq_model(search_dir: str) -> Optional[str]:
    """Return the most recent BDQ run directory within ``search_dir``."""
    if not os.path.isdir(search_dir):
        return None

    latest_dir: Optional[str] = None
    latest_stamp = ""
    for entry in os.listdir(search_dir):
        if not entry.startswith(BDQ_MODEL_PREFIX):
            continue
        full_path = os.path.join(search_dir, entry)
        if not os.path.isdir(full_path):
            continue
        stamp = entry.replace(BDQ_MODEL_PREFIX, "")
        if stamp > latest_stamp:
            latest_stamp = stamp
            latest_dir = full_path
    return latest_dir


def _resolve_checkpoint_path(model_dir: str) -> str:
    candidates = [
        os.path.join(model_dir, "best_model", "best_model.pt"),
        os.path.join(model_dir, "final_model.pt"),
        os.path.join(model_dir, "final_model", "final_model.pt"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"No BDQ checkpoint (.pt) found under {model_dir}")


def _load_vec_normalize(vec_path: str, env_factory: Callable[[], Any]):
    if VecNormalize is None or DummyVecEnv is None:
        return None
    if not os.path.exists(vec_path):
        return None
    dummy_env = DummyVecEnv([env_factory])
    try:
        normalizer = VecNormalize.load(vec_path, dummy_env)
        # Put the normalizer in inference mode without relying on nn.Module APIs.
        # VecNormalize is a VecEnvWrapper, so calling `.eval()` would be forwarded
        # to the underlying DummyVecEnv, which does not implement it.
        normalizer.training = False
        # For safety, disable reward normalization if present to avoid
        # accidentally changing evaluation returns.
        if hasattr(normalizer, "norm_reward"):
            normalizer.norm_reward = False
        # Decouple from the dummy environment to allow standalone use for
        # observation normalization in analysis code.
        normalizer.venv = None
        return normalizer
    finally:
        dummy_env.close()


def load_bdq_artifacts(
    model_dir: str,
    env_factory: Callable[[], Any],
    *,
    device: Optional[torch.device] = None,
) -> BDQArtifacts:
    """Instantiate a BDQAgent and VecNormalize instance from a saved run."""
    checkpoint_path = _resolve_checkpoint_path(model_dir)
    checkpoint = torch.load(checkpoint_path, map_location=device or "cpu")

    env = env_factory()
    agent = BDQAgent(env=env, **checkpoint["hyperparams"])
    agent.policy.load_state_dict(checkpoint["policy"])
    if "target" in checkpoint:
        agent.target.load_state_dict(checkpoint["target"])
    agent.policy.eval()
    agent.target.eval()
    agent.eps = 0.0  # deterministic inference by default

    normalizer = _load_vec_normalize(os.path.join(model_dir, "vec_normalize.pkl"), env_factory)

    return BDQArtifacts(
        agent=agent,
        normalizer=normalizer,
        model_dir=model_dir,
        checkpoint_path=checkpoint_path,
    )


__all__ = ["BDQArtifacts", "find_latest_bdq_model", "load_bdq_artifacts"]
