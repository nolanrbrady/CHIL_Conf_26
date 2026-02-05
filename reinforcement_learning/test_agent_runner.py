import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("ALPACA_FAKE_SB3", "1")

# Allow direct imports from the local reinforcement_learning module without a top-level package
RL_DIR = Path(__file__).resolve().parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

import agent_runner
from agent_runner import AgentSpec, EvalSchedule, RLExperimentRunner, TrainingMonitorCallback, VecEnvConfig


class DummyAlgorithm:
    """Minimal SB3-like algorithm used for testing."""

    def __init__(self, policy, env, tensorboard_log=None, **kwargs):
        self.policy = policy
        self.env = env
        self.tensorboard_log = tensorboard_log
        self.kwargs = kwargs
        self.logger = type("DummyLogger", (), {"name_to_value": {}})()
        self.saved_models = []
        self.learn_total_timesteps = None
        self.set_logger_called = False

    def set_logger(self, logger):
        self.logger = logger
        self.set_logger_called = True

    def learn(self, total_timesteps, callback=None, progress_bar=False):
        self.learn_total_timesteps = total_timesteps
        self.callback = callback

    def save(self, path):
        Path(path + ".zip").parent.mkdir(parents=True, exist_ok=True)
        Path(path + ".zip").write_text("model")


class DummyVecEnv:
    """Stub vectorized env supporting the methods used by the runner."""

    def __init__(self):
        self.saved_path = None
        self.closed = False

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("vec")
        self.saved_path = path

    def close(self):
        self.closed = True


class DummyMonitor(TrainingMonitorCallback):
    """Monitor that already contains loss history for testing persistence."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_history = {
            "actor_loss": [0.1, 0.2],
            "critic_loss": [0.3],
            "ent_coef": [0.01],
        }


class MinimalEnv:
    """Trivial env object with the required API surface."""

    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_agent_spec_sets_default_factories():
    """AgentSpec fills in optional factories and configs correctly."""

    def env_factory():
        return MinimalEnv()

    spec = AgentSpec(
        name="Test Agent",
        algorithm_cls=DummyAlgorithm,
        policy="MlpPolicy",
        model_dir_prefix="test_agent",
        tensorboard_prefix="tensorboard/test",
        train_env_factory=env_factory,
        eval_env_factory=env_factory,
        vec_env_config=VecEnvConfig(n_envs=2),
        eval_vec_env_config=None,
        total_timesteps=10,
        training_hyperparams={},
        eval_schedule=EvalSchedule(eval_freq=5, n_eval_episodes=1),
        random_baseline_episodes=3,
        evaluation_episodes=2,
        target_feature="ADNI_MEM",
    )

    assert spec.random_policy_env_factory is spec.eval_env_factory
    assert spec.eval_vec_env_config.n_envs == 1
    assert spec.analysis_config.title.startswith("Test Agent")
    assert spec.analysis_config.target_feature == "ADNI_MEM"


def test_runner_executes_pipeline_and_saves_artifacts(tmp_path, monkeypatch):
    """Full runner smoke test covering analysis, training, evaluation, and artifact outputs."""

    analysis_calls = {"print": 0, "check": 0}
    random_calls = []
    eval_calls = []
    action_stats_logged = {}

    def fake_print_env(env, **kwargs):
        analysis_calls["print"] += 1

    def fake_check_env(env):
        analysis_calls["check"] += 1

    def fake_make_vec_envs(env_fn, n_envs, **kwargs):
        return DummyVecEnv()

    def fake_configure_logger(model, log_dir):
        Path(log_dir).mkdir(parents=True, exist_ok=True)

    def fake_eval_random(env_fn, n_episodes, target_feature):
        random_calls.append((n_episodes, target_feature))
        return {
            "mean_reward": 0.1,
            "std_reward": 0.01,
            "episode_rewards": [0.1],
            "medical_outcomes": [{"adni_mem_change": 0.0}],
        }

    def fake_eval_trained(model, vec_env, env_fn, random_baseline, n_episodes, target_feature, collect_action_stats):
        eval_calls.append(
            {
                "n_episodes": n_episodes,
                "target_feature": target_feature,
                "collect_action_stats": collect_action_stats,
            }
        )
        stats = {
            "mean_reward": 1.5,
            "std_reward": 0.2,
            "improvement": 1.4,
            "percent_improvement": 140.0,
            "significant": True,
            "p_value": 0.01,
            "performance_level": "GOOD",
            "assessment": "Solid improvement",
        }
        medical = [{"adni_mem_change": 0.5}]
        action_stats = [np.array([0.6, 0.2, 0.1])]
        return [1.0, 2.0], medical, stats, action_stats

    def fake_action_handler(stats):
        action_stats_logged["values"] = stats

    monkeypatch.setattr(agent_runner, "print_env_overview", fake_print_env)
    monkeypatch.setattr(agent_runner, "check_env", fake_check_env)
    monkeypatch.setattr(agent_runner, "make_vec_envs", fake_make_vec_envs)
    monkeypatch.setattr(agent_runner, "configure_model_logger", fake_configure_logger)
    monkeypatch.setattr(agent_runner, "evaluate_random_policy_common", fake_eval_random)
    monkeypatch.setattr(agent_runner, "evaluate_trained_model_common", fake_eval_trained)
    monkeypatch.setattr(agent_runner, "EvalCallback", lambda *args, **kwargs: object())
    monkeypatch.setattr(agent_runner, "CallbackList", lambda callbacks: callbacks)

    def env_factory():
        return MinimalEnv()

    spec = AgentSpec(
        name="Test PPO",
        algorithm_cls=DummyAlgorithm,
        policy="MlpPolicy",
        model_dir_prefix=str(tmp_path / "ppo"),
        tensorboard_prefix=str(tmp_path / "tb" / "ppo"),
        train_env_factory=env_factory,
        eval_env_factory=env_factory,
        analysis_env_factory=env_factory,
        vec_env_config=VecEnvConfig(n_envs=1),
        eval_vec_env_config=VecEnvConfig(n_envs=1),
        total_timesteps=100,
        training_hyperparams={"learning_rate": 1e-3},
        eval_schedule=EvalSchedule(eval_freq=10, n_eval_episodes=2),
        random_baseline_episodes=4,
        evaluation_episodes=3,
        target_feature="ADNI_MEM",
        collect_action_stats=True,
        action_stats_handler=fake_action_handler,
        monitor_callback_cls=DummyMonitor,
    )

    runner = RLExperimentRunner(spec)
    assert runner.run()

    # Environment analysis ran
    assert analysis_calls["print"] == 1
    assert analysis_calls["check"] == 1

    # Baseline and evaluation invoked with expected settings
    assert random_calls == [(4, "ADNI_MEM")]
    assert eval_calls == [
        {"n_episodes": 3, "target_feature": "ADNI_MEM", "collect_action_stats": True}
    ]
    assert "values" in action_stats_logged

    # Artifacts saved
    results_path = list(tmp_path.glob("**/evaluation_results.csv"))
    baseline_path = list(tmp_path.glob("**/random_baseline_results.csv"))
    comparison_path = list(tmp_path.glob("**/performance_comparison.csv"))
    losses_path = list(tmp_path.glob("**/training_losses.csv"))

    for path_list in (results_path, baseline_path, comparison_path, losses_path):
        assert path_list, "Expected artifact missing"
        assert path_list[0].stat().st_size > 0
