"""
This module provides a PyTorch implementation of a **Branching Dueling Q‑Network**
architecture and a minimal training loop reminiscent of the style used in
Stable Baselines3.  Unlike the TensorFlow implementation found in the
`action‑branching‑agents` repository, this code is self‑contained and uses
PyTorch throughout.

The core idea behind the Branching Dueling Q‑Network (BDQ) is to factorise
the Q‑function over multi‑dimensional discrete action spaces by learning a
shared representation of the state and then separate “branches” (one per
action dimension) that estimate advantages for each discrete choice.  A
separate state‑value branch is also learned.  The final Q‑value for each
sub‑action is obtained by combining the state value and the centred
advantages.  This design follows the description in the original paper
“Action Branching Architectures for Deep Reinforcement Learning” (Tavakoli
et al., 2018)【890731091122211†L224-L266】.

The `BranchingQNetwork` class below implements this architecture in a
way similar to how policies are built in Stable Baselines3: it exposes a
callable module that takes an observation and returns a list of
Q‑value tensors, one per action dimension.  A minimal `BDQAgent` class is
provided to illustrate how one might train this network using a replay
buffer, target network and epsilon‑greedy exploration.  While this agent is
not a drop‑in replacement for Stable Baselines3’s `DQN` (which currently
supports only single‑discrete action spaces and no dueling or branching),
the high‑level structure and naming follow SB3 conventions (e.g. `policy`,
`learn`, `predict`).

Example
-------

```python
import gymnasium as gym
from gymnasium.spaces import MultiDiscrete
from bdq import BDQAgent

# Define a simple environment with two discrete action dimensions
class DummyEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Box(low=-1.0, high=1.0,
                                                 shape=(4,), dtype=float)
        # Two action dimensions, each with 3 possible values
        self.action_space = MultiDiscrete([3, 3])
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.observation_space.sample(), {}
    def step(self, action):
        # Return a random next state and a reward based on the sum of actions
        obs = self.observation_space.sample()
        reward = float(sum(action))
        done = False
        return obs, reward, done, False, {}

env = DummyEnv()
agent = BDQAgent(env,
                 hidden_dims_common=[64, 64],
                 hidden_dims_action=[32],
                 hidden_dims_value=[32],
                 learning_rate=1e-3)

# Train for a few thousand steps
agent.learn(total_timesteps=5000, train_freq=32, batch_size=64)

# Predict an action
obs, _ = env.reset()
action, _ = agent.predict(obs, deterministic=True)
print("Predicted action:", action)
```

Note
----
This implementation is intended as a didactic example.  It omits a
number of features found in mature libraries (e.g. multi‑process
environments, learning rate schedules, per‑branch experience weights
and advanced exploration strategies).  Nonetheless, it demonstrates how
to structure a branching dueling Q‑network and train it end‑to‑end.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from gymnasium.spaces import MultiBinary
except ImportError:  # pragma: no cover - optional dependency fallback
    MultiBinary = None  # type: ignore

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - tqdm not installed
    tqdm = None  # type: ignore


class BranchingQNetwork(nn.Module):
    """PyTorch implementation of the Branching Dueling Q‑Network.

    Parameters
    ----------
    obs_dim : int
        Dimension of the flattened observation vector.
    action_dims : Sequence[int]
        A sequence containing the number of discrete actions in each
        action branch.  For a `gymnasium.spaces.MultiDiscrete([n1, n2, ...])`
        action space, this would be ``[n1, n2, ...]``.
    hidden_dims_common : Sequence[int]
        Sizes of the hidden layers of the shared (common) network.
    hidden_dims_action : Sequence[int]
        Sizes of the hidden layers of each action branch.  The same
        architecture is used for all branches.
    hidden_dims_value : Sequence[int]
        Sizes of the hidden layers of the state‑value network.  Only
        used if ``dueling`` is ``True``.
    dueling : bool, default=True
        Whether to use the dueling architecture.  When enabled, the
        network outputs a state value and action advantages, then
        combines them as ``Q(s,a) = V(s) + (A(s,a) - mean_i A(s,i))``.
    aggregator : str, default="reduceLocalMean"
        Aggregation method for the dueling architecture.  Currently only
        ``reduceLocalMean`` and ``naive`` are supported.  ``reduceLocalMean``
        corresponds to subtracting the mean advantage per branch【890731091122211†L224-L266】.

    Notes
    -----
    This class is inspired by the `_mlp_branching` and ``mlp_branching``
    functions in the original TensorFlow implementation【890731091122211†L224-L266】.  It
    constructs a shared trunk followed by separate fully‑connected heads
    for each action branch, and (optionally) a state value head.
    """

    def __init__(self,
                 obs_dim: int,
                 action_dims: Sequence[int],
                 hidden_dims_common: Sequence[int],
                 hidden_dims_action: Sequence[int],
                 hidden_dims_value: Sequence[int],
                 dueling: bool = True,
                 aggregator: str = "reduceLocalMean"):  # aggregator options: reduceLocalMean, naive
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dims = list(action_dims)
        self.num_branches = len(self.action_dims)
        self.dueling = dueling
        self.aggregator = aggregator

        # Shared network (common trunk)
        common_layers: List[nn.Module] = []
        input_dim = obs_dim
        for hidden in hidden_dims_common:
            common_layers.append(nn.Linear(input_dim, hidden))
            common_layers.append(nn.ReLU())
            input_dim = hidden
        self.common_net = nn.Sequential(*common_layers) if common_layers else None

        # Action advantage branches
        self.action_nets = nn.ModuleList()
        for branch_actions in self.action_dims:
            branch_layers: List[nn.Module] = []
            branch_input_dim = input_dim  # use last dimension of common net
            # Hidden layers for this branch
            for hidden in hidden_dims_action:
                branch_layers.append(nn.Linear(branch_input_dim, hidden))
                branch_layers.append(nn.ReLU())
                branch_input_dim = hidden
            # Final layer outputs per‑branch advantages
            branch_layers.append(nn.Linear(branch_input_dim, branch_actions))
            self.action_nets.append(nn.Sequential(*branch_layers))

        # State value network (only when dueling)
        if self.dueling:
            value_layers: List[nn.Module] = []
            value_input_dim = input_dim
            for hidden in hidden_dims_value:
                value_layers.append(nn.Linear(value_input_dim, hidden))
                value_layers.append(nn.ReLU())
                value_input_dim = hidden
            value_layers.append(nn.Linear(value_input_dim, 1))
            self.value_net = nn.Sequential(*value_layers)
        else:
            self.value_net = None

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Compute Q‑values for all sub‑actions.

        Parameters
        ----------
        x : torch.Tensor
            A batch of observations of shape ``(batch_size, obs_dim)``.

        Returns
        -------
        q_values : List[torch.Tensor]
            A list containing a tensor of Q‑values for each action branch.  Each
            tensor has shape ``(batch_size, branch_actions)``.
        """
        if self.common_net is not None:
            features = self.common_net(x)
        else:
            features = x

        advantages = []
        for branch_net in self.action_nets:
            adv = branch_net(features)  # (batch, branch_actions)
            advantages.append(adv)

        if not self.dueling:
            return advantages

        # Compute state value V(s) once and share across branches
        state_values = self.value_net(features)  # (batch, 1)

        q_values: List[torch.Tensor] = []
        for adv in advantages:
            if self.aggregator == "reduceLocalMean":
                # Subtract mean advantage per branch
                adv_centered = adv - adv.mean(dim=1, keepdim=True)
            elif self.aggregator == "naive":
                # No centering
                adv_centered = adv
            else:
                raise ValueError(f"Unsupported aggregator: {self.aggregator}")
            # Broadcast state value to match advantage shape
            q = state_values + adv_centered
            q_values.append(q)

        return q_values

    def q_values(self, x: torch.Tensor) -> torch.Tensor:
        """Return concatenated Q‑values across all branches.

        This convenience method concatenates the per‑branch Q‑values into a
        single tensor of shape ``(batch_size, sum(action_dims))``.  It can be
        useful for logging or computing global argmax, but note that BDQ
        treats each branch independently when selecting actions and updating
        the Q‑function.
        """
        q_values = self.forward(x)
        return torch.cat(q_values, dim=1)


class ReplayBuffer:
    """A simple replay buffer for multi‑discrete actions.

    Experiences are stored as tuples ``(state, action, reward, next_state, done)``.
    The actions are stored as a tensor of shape ``(num_branches,)``.  This
    implementation does not perform any prioritisation or weighting; it
    randomly samples a batch of experiences for training.
    """

    def __init__(self, buffer_size: int, obs_dim: int, action_branches: int):
        self.buffer_size = buffer_size
        self.obs_buf = torch.zeros((buffer_size, obs_dim), dtype=torch.float32)
        self.next_obs_buf = torch.zeros((buffer_size, obs_dim), dtype=torch.float32)
        self.actions_buf = torch.zeros((buffer_size, action_branches), dtype=torch.long)
        self.rewards_buf = torch.zeros(buffer_size, dtype=torch.float32)
        self.dones_buf = torch.zeros(buffer_size, dtype=torch.float32)
        self.ptr = 0
        self.size = 0

    def add(self, obs: Iterable[float], action: Sequence[int], reward: float,
            next_obs: Iterable[float], done: bool) -> None:
        idx = self.ptr % self.buffer_size
        self.obs_buf[idx] = torch.as_tensor(obs, dtype=torch.float32)
        self.actions_buf[idx] = torch.as_tensor(action, dtype=torch.long)
        self.rewards_buf[idx] = reward
        self.next_obs_buf[idx] = torch.as_tensor(next_obs, dtype=torch.float32)
        self.dones_buf[idx] = float(done)
        self.ptr += 1
        self.size = min(self.size + 1, self.buffer_size)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.size >= batch_size, "Not enough samples in the buffer"
        idxs = torch.randint(0, self.size, size=(batch_size,))
        return (self.obs_buf[idxs],
                self.actions_buf[idxs],
                self.rewards_buf[idxs],
                self.next_obs_buf[idxs],
                self.dones_buf[idxs])


@dataclass
class BDQAgent:
    """A minimal agent implementing the Branching Dueling Q‑learning algorithm.

    Parameters
    ----------
    env : gym.Env
        The environment must have a ``MultiDiscrete`` action space and a
        numeric observation space that can be flattened into a 1D vector.
    hidden_dims_common : Sequence[int]
        Hidden layer sizes for the shared network.
    hidden_dims_action : Sequence[int]
        Hidden layer sizes for each action branch.
    hidden_dims_value : Sequence[int]
        Hidden layer sizes for the state value network (only used if
        ``dueling`` is True).
    dueling : bool, default=True
        Whether to use the dueling architecture.
    aggregator : str, default="reduceLocalMean"
        Aggregator method for dueling (``reduceLocalMean`` or ``naive``).
    learning_rate : float, default=1e-3
        Learning rate for the Adam optimizer.
    gamma : float, default=0.99
        Discount factor for future rewards.
    buffer_size : int, default=100_000
        Maximum size of the replay buffer.
    tau : float, default=0.005
        Soft update coefficient for the target network: ``target = (1 - tau) * target + tau * policy``.
    initial_eps : float, default=1.0
        Initial epsilon for epsilon‑greedy exploration.
    final_eps : float, default=0.05
        Final epsilon after linear decay.
    exploration_fraction : float, default=0.1
        Fraction of total timesteps over which epsilon is linearly decayed.
    use_double_q : bool, default=True
        Whether to use the Double Q‑learning target as in Dueling DDQN/BDQ
        (online network selects actions, target network evaluates them).  When
        False, a plain DQN‑style target is used (target network both selects and
        evaluates actions).

    Notes
    -----
    The interface of this class resembles that of Stable Baselines3’s
    algorithms: it exposes a ``policy`` attribute (the neural network), a
    ``learn`` method for training and a ``predict`` method for inference.
    However, the implementation here is simplified and single‑threaded.
    """

    env: any
    hidden_dims_common: Sequence[int]
    hidden_dims_action: Sequence[int]
    hidden_dims_value: Sequence[int]
    dueling: bool = True
    aggregator: str = "reduceLocalMean"
    learning_rate: float = 1e-3
    gamma: float = 0.99
    buffer_size: int = 100_000
    tau: float = 0.005
    initial_eps: float = 1.0
    final_eps: float = 0.05
    exploration_fraction: float = 0.1
    use_double_q: bool = True

    def __post_init__(self):
        # Validate action space
        action_space = getattr(self.env, "action_space", None)
        if action_space is None:
            raise ValueError("Environment must define an action_space")
        if hasattr(action_space, "nvec"):
            self.action_dims = [int(n) for n in action_space.nvec]
        elif MultiBinary is not None and isinstance(action_space, MultiBinary):
            self.action_dims = [2] * int(action_space.n)
        else:
            raise ValueError(
                "Environment must have a gymnasium.spaces.MultiDiscrete or MultiBinary action space"
            )

        # Determine observation dimension
        obs_space = self.env.observation_space
        if hasattr(obs_space, "shape"):
            self.obs_dim = int(math.prod(obs_space.shape))
        else:
            raise ValueError("Observation space must have a numeric shape")

        # Create policy network and target network
        self.policy = BranchingQNetwork(
            obs_dim=self.obs_dim,
            action_dims=self.action_dims,
            hidden_dims_common=self.hidden_dims_common,
            hidden_dims_action=self.hidden_dims_action,
            hidden_dims_value=self.hidden_dims_value,
            dueling=self.dueling,
            aggregator=self.aggregator,
        )
        self.target = BranchingQNetwork(
            obs_dim=self.obs_dim,
            action_dims=self.action_dims,
            hidden_dims_common=self.hidden_dims_common,
            hidden_dims_action=self.hidden_dims_action,
            hidden_dims_value=self.hidden_dims_value,
            dueling=self.dueling,
            aggregator=self.aggregator,
        )
        self.target.load_state_dict(self.policy.state_dict())
        self.target.eval()

        # Optimiser
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.learning_rate)

        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_size=self.buffer_size,
                                          obs_dim=self.obs_dim,
                                          action_branches=len(self.action_dims))

        # Exploration schedule
        self.eps = self.initial_eps
        self.eps_decay = None  # computed in learn()

        # Other counters
        self.num_timesteps = 0

    def _select_action(self, obs: Iterable[float], deterministic: bool = False) -> List[int]:
        """Select an action using the current policy and epsilon‑greedy exploration."""
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy(obs_tensor)
        explore = not deterministic and random.random() < self.eps
        actions: List[int] = []
        if explore:
            # Sample a full random joint action so branches do not mix greedy/random components.
            for dim_size in self.action_dims:
                actions.append(random.randrange(dim_size))
        else:
            for branch_q in q_values:
                action = int(torch.argmax(branch_q, dim=1).item())
                actions.append(action)
        return actions

    def predict(self, observation: Iterable[float], deterministic: bool = False) -> Tuple[List[int], None]:
        """Return the action predicted by the policy.

        Parameters
        ----------
        observation : iterable
            The current observation from the environment.
        deterministic : bool, default=False
            If True, use greedy actions (no exploration).

        Returns
        -------
        actions : list of int
            Discrete actions for each branch.
        state : None
            Included for API compatibility with SB3; always returns ``None``.
        """
        return self._select_action(observation, deterministic), None

    def learn(self,
              total_timesteps: int,
              train_freq: int = 1,
              batch_size: int = 64,
              target_update_interval: int = 1000) -> None:
        """Train the agent for a fixed number of environment steps.

        Parameters
        ----------
        total_timesteps : int
            Number of environment steps to run.
        train_freq : int, default=1
            Frequency (in environment steps) at which to sample from the
            replay buffer and perform a gradient update.  In other words, the
            network is updated every ``train_freq`` steps.
        batch_size : int, default=64
            Size of the mini‑batches drawn from the replay buffer during
            updates.
        target_update_interval : int, default=1000
            Frequency (in gradient update steps) at which the target network
            parameters are softly updated towards the policy network.
        """
        # Compute epsilon decay schedule
        self.eps_decay = (self.initial_eps - self.final_eps) / max(int(self.exploration_fraction * total_timesteps), 1)

        obs, _info = self.env.reset()
        update_steps = 0
        for t in range(total_timesteps):
            self.num_timesteps += 1
            # Select and execute action
            action = self._select_action(obs, deterministic=False)
            next_obs, reward, terminated, truncated, _info = self.env.step(action)
            done = terminated or truncated

            # Store transition in the replay buffer
            self.replay_buffer.add(obs, action, reward, next_obs, done)
            obs = next_obs if not done else self.env.reset()[0]

            # Decay epsilon linearly
            if self.eps > self.final_eps:
                self.eps -= self.eps_decay
                self.eps = max(self.eps, self.final_eps)

            # Train the policy if enough samples are collected
            if t % train_freq == 0 and self.replay_buffer.size >= batch_size:
                self._train_step(batch_size)
                update_steps += 1
                # Soft update of the target network
                if update_steps % target_update_interval == 0:
                    self._soft_update(self.policy, self.target, self.tau)

    def _train_step(self, batch_size: int) -> None:
        """Sample a batch from the replay buffer and perform a gradient update."""
        obs_batch, actions_batch, rewards_batch, next_obs_batch, dones_batch = self.replay_buffer.sample(batch_size)

        # Current Q‑values per branch Q_j(s, a_j)
        q_values = self.policy(obs_batch)  # list of (batch, branch_actions)

        # Compute Q_j(s, a_j) for the taken actions in each branch
        q_sa_list: List[torch.Tensor] = []
        for branch_idx, branch_q in enumerate(q_values):
            # gather expects index tensor of shape (batch, 1)
            actions_branch = actions_batch[:, branch_idx].unsqueeze(1)
            q_sa = branch_q.gather(1, actions_branch).squeeze(1)
            q_sa_list.append(q_sa)

        # Next‑state Q‑values for computing the Bellman target.
        #
        # If Double Q‑learning is enabled, we follow the Dueling DDQN/BDQ
        # formulation: the *online* (policy) network selects the greedy action
        # in each branch, and the *target* network evaluates those actions.
        # Otherwise, we fall back to a plain DQN‑style target where the target
        # network both selects and evaluates the max action per branch.
        next_q_max_list: List[torch.Tensor] = []
        if self.use_double_q:
            with torch.no_grad():
                next_q_online = self.policy(next_obs_batch)
                next_q_target = self.target(next_obs_batch)
            for branch_online, branch_target in zip(next_q_online, next_q_target):
                # Online network selects argmax action indices
                next_actions_online = branch_online.argmax(dim=1, keepdim=True)
                # Target network evaluates those actions
                next_q = branch_target.gather(1, next_actions_online).squeeze(1)
                next_q_max_list.append(next_q)
        else:
            with torch.no_grad():
                next_q_values = self.target(next_obs_batch)
            for next_branch_q in next_q_values:
                # Max over actions for each branch (standard DQN target)
                next_q_max, _ = next_branch_q.max(dim=1)
                next_q_max_list.append(next_q_max)

        # In the original BDQ formulation (Tavakoli et al., 2018), a *global*
        # Q(s, a_1, ..., a_D) is defined by aggregating the per‑branch values:
        #
        #   Q_total(s, a) = (1 / D) * sum_j Q_j(s, a_j)
        #
        # The Bellman target is then:
        #
        #   y = r + gamma * max_{a'} Q_total(s', a')
        #
        # Because the argmax over the joint action factorises across branches,
        # we can implement this as:
        #   max_{a'} Q_total(s', a') = mean_j max_{a'_j} Q_j(s', a'_j)
        #
        # According to the paper, we compute a *shared* target y and use it for
        # all branches. The loss is then computed per branch, with each branch
        # learning to predict this shared target. This ensures that each branch
        # learns to contribute correctly to the global Q-value.
        next_q_max_stacked = torch.stack(next_q_max_list, dim=1)  # (batch, num_branches)
        next_q_total_max = next_q_max_stacked.mean(dim=1)         # (batch,)
        targets = rewards_batch + self.gamma * next_q_total_max * (1.0 - dones_batch)

        # Compute loss per branch: each branch j learns to predict the shared target
        # using its own Q-value Q_j(s, a_j). The total loss is the mean over branches.
        # This is the correct BDQ formulation from the paper.
        loss_per_branch = []
        for q_sa in q_sa_list:
            branch_loss = F.mse_loss(q_sa, targets)
            loss_per_branch.append(branch_loss)
        loss = torch.stack(loss_per_branch).mean()

        # Gradient step
        self.optimizer.zero_grad()
        loss.backward()
        # Optional gradient clipping (similar to SB3's norm clipping)
        nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=10.0)
        self.optimizer.step()

    @staticmethod
    def _soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
        """Perform a soft update of the target network parameters.

        target = (1 - tau) * target + tau * source
        """
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - tau) + source_param.data * tau)


class _VecEnvAdapter:
    """Wraps a Stable-Baselines3 VecEnv so BDQAgent can interact with it like a single env."""

    def __init__(self, vec_env):
        self.vec_env = vec_env
        self.observation_space = vec_env.observation_space
        self.action_space = vec_env.action_space
        self._pending_reset_obs: Optional[np.ndarray] = None

    def reset(self):
        if self._pending_reset_obs is not None:
            obs = self._pending_reset_obs
            self._pending_reset_obs = None
            return obs, {}
        obs = self.vec_env.reset()
        return obs[0], {}

    def step(self, action: Sequence[int]):
        action_arr = np.array(action, dtype=np.int64)
        if action_arr.ndim == 1:
            action_arr = action_arr.reshape(1, -1)
        obs, rewards, dones, infos = self.vec_env.step(action_arr)
        info = infos[0] if isinstance(infos, (list, tuple)) else infos
        info = {} if info is None else dict(info)
        terminated = bool(dones[0])
        truncated = bool(info.get("TimeLimit.truncated", False) or info.get("terminal_truncated", False))
        reward = float(rewards[0])
        terminal_obs = info.get("terminal_observation")
        next_obs = np.array(terminal_obs) if terminal_obs is not None else obs[0]
        if terminated or truncated:
            # VecEnv already performed the automatic reset; capture the new start obs.
            self._pending_reset_obs = obs[0]
        return next_obs, reward, terminated, truncated, info

    def close(self):
        self.vec_env.close()


class BranchingDQNAlgorithm:
    """SB3-style wrapper around :class:`BDQAgent` for use with RLExperimentRunner."""

    def __init__(self, policy: str, vec_env, tensorboard_log: Optional[str] = None, **kwargs):
        del policy  # Policy nets are configured through kwargs for BDQAgent.
        self.vec_env = vec_env
        self.tensorboard_log = tensorboard_log
        self.logger = None
        self.num_timesteps = 0

        self.train_freq = kwargs.pop('train_freq', 1)
        self.batch_size = kwargs.pop('batch_size', 64)
        self.target_update_interval = kwargs.pop('target_update_interval', 1000)

        agent_keys = {
            'hidden_dims_common',
            'hidden_dims_action',
            'hidden_dims_value',
            'learning_rate',
            'gamma',
            'buffer_size',
            'tau',
            'initial_eps',
            'final_eps',
            'exploration_fraction',
            'use_double_q',
            'dueling',
            'aggregator',
        }
        agent_kwargs = {k: kwargs.pop(k) for k in list(kwargs.keys()) if k in agent_keys}
        if kwargs:
            raise ValueError(f"Unexpected BDQ hyperparameters: {list(kwargs.keys())}")

        self.env_adapter = _VecEnvAdapter(vec_env)
        self.agent = BDQAgent(env=self.env_adapter, **agent_kwargs)
        self.policy = self.agent.policy

    def set_logger(self, logger):
        self.logger = logger

    def get_env(self):
        return self.vec_env

    def get_vec_normalize_env(self):
        return self.vec_env

    def predict(
        self,
        observation: np.ndarray,
        state: Optional[np.ndarray] = None,
        episode_start: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
        deterministic: bool = True,
    ):
        obs = observation[0] if isinstance(observation, np.ndarray) and observation.ndim >= 2 else observation
        action, _ = self.agent.predict(obs, deterministic=deterministic)
        return np.array([action], dtype=np.int64), None

    def learn(self, total_timesteps: int, callback=None, progress_bar: bool = False):
        self.agent.num_timesteps = 0
        self.num_timesteps = 0

        exploration_steps = max(int(self.agent.exploration_fraction * total_timesteps), 1)
        self.agent.eps = self.agent.initial_eps
        self.agent.eps_decay = (self.agent.initial_eps - self.agent.final_eps) / exploration_steps

        if callback is not None:
            callback.init_callback(self)
            callback.on_training_start({}, {})

        obs, _ = self.env_adapter.reset()
        ep_reward = 0.0
        ep_length = 0
        update_steps = 0
        iterator: Iterable[int]
        if progress_bar and tqdm is not None:
            iterator = tqdm(range(total_timesteps), desc="BDQ training")
        else:
            iterator = range(total_timesteps)

        for step in iterator:
            action = self.agent._select_action(obs, deterministic=False)
            next_obs, reward, terminated, truncated, info = self.env_adapter.step(action)
            done = terminated or truncated

            self.agent.replay_buffer.add(obs, action, reward, next_obs, done)
            obs = next_obs if not done else self.env_adapter.reset()[0]

            self.agent.num_timesteps += 1
            self.num_timesteps = self.agent.num_timesteps

            ep_reward += reward
            ep_length += 1

            if self.agent.eps > self.agent.final_eps:
                self.agent.eps = max(self.agent.final_eps, self.agent.eps - self.agent.eps_decay)

            if step % self.train_freq == 0 and self.agent.replay_buffer.size >= self.batch_size:
                self.agent._train_step(self.batch_size)
                update_steps += 1
                if update_steps % self.target_update_interval == 0:
                    self.agent._soft_update(self.agent.policy, self.agent.target, self.agent.tau)

            info = info or {}
            callback_info = dict(info)
            if done:
                callback_info.setdefault('episode', {'r': float(ep_reward), 'l': ep_length})
                ep_reward = 0.0
                ep_length = 0

            if callback is not None:
                callback.update_locals({
                    'dones': np.array([done], dtype=bool),
                    'infos': [callback_info],
                    'rewards': np.array([reward], dtype=float),
                })
                if not callback.on_step():
                    break

        if progress_bar and tqdm is not None and hasattr(iterator, 'close'):
            iterator.close()  # type: ignore[attr-defined]

        if callback is not None:
            callback.on_training_end()

        return self

    def save(self, path: str):
        dir_path = os.path.dirname(path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        torch.save(
            {
                'policy': self.agent.policy.state_dict(),
                'target': self.agent.target.state_dict(),
                'hyperparams': {
                    'hidden_dims_common': self.agent.hidden_dims_common,
                    'hidden_dims_action': self.agent.hidden_dims_action,
                    'hidden_dims_value': self.agent.hidden_dims_value,
                    'learning_rate': self.agent.learning_rate,
                    'gamma': self.agent.gamma,
                    'buffer_size': self.agent.buffer_size,
                    'tau': self.agent.tau,
                    'initial_eps': self.agent.initial_eps,
                    'final_eps': self.agent.final_eps,
                    'exploration_fraction': self.agent.exploration_fraction,
                    'use_double_q': self.agent.use_double_q,
                    'dueling': self.agent.dueling,
                    'aggregator': self.agent.aggregator,
                },
            },
            f"{path}.pt" if not path.endswith(".pt") else path,
        )


__all__ = ["BranchingQNetwork", "BDQAgent", "ReplayBuffer", "BranchingDQNAlgorithm"]
