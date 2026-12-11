"""Module 8: Reinforcement Learning — Q-Learning Traffic Signal Agent vs Fixed-Time Control."""

from __future__ import annotations

import random


def train_q_learning(episodes=500, seed=7):
    """States: 0=low traffic, 1=high traffic. Actions: 0=short, 1=long green."""
    rng = random.Random(seed)
    q = [[0.0, 0.0], [0.0, 0.0]]
    alpha, gamma, epsilon = 0.2, 0.9, 0.15
    for _ in range(episodes):
        state = rng.choice([0, 1])
        action = rng.randrange(2) if rng.random() < epsilon else max(range(2), key=lambda a: q[state][a])
        reward = 10 if action == state else -5
        next_state = rng.choice([0, 1])
        q[state][action] += alpha * (reward + gamma * max(q[next_state]) - q[state][action])
    policy = [max(range(2), key=lambda action: q[state][action]) for state in (0, 1)]
    return q, policy


STATE_LABELS = [
    "Low Traffic | No Emergency",
    "Medium Traffic | No Emergency",
    "High Traffic | No Emergency",
    "Low Traffic | EMERGENCY",
    "Medium Traffic | EMERGENCY",
    "High Traffic | EMERGENCY",
]

ACTION_LABELS = [
    "Short Green (20s)",
    "Normal Green (35s)",
    "Long Green (55s)",
    "Emergency Priority (60s)",
]


def _step_environment(state_idx: int, action_idx: int, rng: random.Random) -> tuple[int, int, float]:
    """Simulate reward matching Module 8 specification:
    +10 reduced wait, +20 reduced congestion, -5 unnecessary red/waste, -20 emergency delayed.
    """
    density = state_idx % 3       # 0=Low, 1=Medium, 2=High
    emergency = state_idx >= 3    # True if emergency present

    if emergency:
        if action_idx == 3:
            reward = 20 + 10   # Emergency cleared + congestion reduced
            wait_time = 6.0
        else:
            reward = -20       # Emergency vehicle delayed
            wait_time = 48.0
    else:
        if density == 0:
            if action_idx == 0:
                reward, wait_time = 10, 14.0
            elif action_idx == 1:
                reward, wait_time = 2, 20.0
            else:
                reward, wait_time = -5, 32.0   # Unnecessary red for cross traffic
        elif density == 1:
            if action_idx == 1:
                reward, wait_time = 15, 22.0
            elif action_idx == 2:
                reward, wait_time = 5, 26.0
            elif action_idx == 0:
                reward, wait_time = -5, 38.0
            else:
                reward, wait_time = -5, 35.0
        else:  # High traffic
            if action_idx == 2:
                reward, wait_time = 20, 24.0
            elif action_idx == 3:
                reward, wait_time = 10, 28.0
            elif action_idx == 1:
                reward, wait_time = -5, 45.0
            else:
                reward, wait_time = -10, 62.0

    # Transition to next state
    next_density = rng.choices([0, 1, 2], weights=[0.35, 0.4, 0.25])[0]
    next_emergency = 1 if rng.random() < 0.15 else 0
    next_state = next_emergency * 3 + next_density
    return next_state, reward, wait_time


def train_smart_signal_rl(episodes: int = 600, alpha: float = 0.15, gamma: float = 0.9, seed: int = 42) -> dict:
    """Train 6-state x 4-action Q-Learning agent and compare against Fixed-Time 35s controller."""
    rng = random.Random(seed)
    q_table = [[0.0] * 4 for _ in range(6)]
    episode_rewards = []
    rl_wait_history = []
    fixed_wait_history = []

    for ep in range(episodes):
        epsilon = max(0.05, 0.45 * (1.0 - ep / max(1, episodes)))
        state = rng.randrange(6)
        ep_reward = 0.0
        ep_rl_wait = []
        ep_fixed_wait = []

        for _ in range(25):
            if rng.random() < epsilon:
                action = rng.randrange(4)
            else:
                action = max(range(4), key=lambda a: q_table[state][a])

            next_state, reward, wait_rl = _step_environment(state, action, rng)
            _, _, wait_fixed = _step_environment(state, 1, random.Random(ep * 100 + state))

            td_target = reward + gamma * max(q_table[next_state])
            q_table[state][action] += alpha * (td_target - q_table[state][action])

            ep_reward += reward
            ep_rl_wait.append(wait_rl)
            ep_fixed_wait.append(wait_fixed)
            state = next_state

        episode_rewards.append(round(ep_reward, 2))
        rl_wait_history.append(round(sum(ep_rl_wait) / len(ep_rl_wait), 2))
        fixed_wait_history.append(round(sum(ep_fixed_wait) / len(ep_fixed_wait), 2))

    learned_policy = []
    for s_idx, s_name in enumerate(STATE_LABELS):
        best_a = max(range(4), key=lambda a: q_table[s_idx][a])
        learned_policy.append({
            "State": s_name,
            "Best Learned Action": ACTION_LABELS[best_a],
            "Max Q-Value": round(q_table[s_idx][best_a], 2),
        })

    # Post-training evaluation over 200 greedy steps
    eval_rng = random.Random(seed + 99)
    eval_rl_waits, eval_fixed_waits = [], []
    eval_rl_rewards, eval_fixed_rewards = [], []
    for _ in range(200):
        st = eval_rng.randrange(6)
        best_a = max(range(4), key=lambda a: q_table[st][a])
        _, r_rl, w_rl = _step_environment(st, best_a, eval_rng)
        _, r_fx, w_fx = _step_environment(st, 1, eval_rng)
        eval_rl_waits.append(w_rl)
        eval_fixed_waits.append(w_fx)
        eval_rl_rewards.append(r_rl)
        eval_fixed_rewards.append(r_fx)

    avg_rl_wait = round(sum(eval_rl_waits) / len(eval_rl_waits), 2)
    avg_fixed_wait = round(sum(eval_fixed_waits) / len(eval_fixed_waits), 2)
    wait_reduction_pct = round((1 - avg_rl_wait / max(0.01, avg_fixed_wait)) * 100, 1)

    return {
        "q_table": [[round(v, 2) for v in row] for row in q_table],
        "state_labels": STATE_LABELS,
        "action_labels": ACTION_LABELS,
        "learned_policy": learned_policy,
        "episode_rewards": episode_rewards,
        "rl_wait_history": rl_wait_history,
        "fixed_wait_history": fixed_wait_history,
        "avg_rl_wait": avg_rl_wait,
        "avg_fixed_wait": avg_fixed_wait,
        "wait_reduction_pct": wait_reduction_pct,
        "avg_rl_reward": round(sum(eval_rl_rewards) / len(eval_rl_rewards), 2),
        "avg_fixed_reward": round(sum(eval_fixed_rewards) / len(eval_fixed_rewards), 2),
    }


def demo():
    q, policy = train_q_learning()
    rich = train_smart_signal_rl(episodes=300)
    return {
        "q_table": [[round(value, 2) for value in row] for row in q],
        "policy": {
            "low_traffic": "long" if policy[0] else "short",
            "high_traffic": "long" if policy[1] else "short",
        },
        "smart_signal_avg_rl_wait": rich["avg_rl_wait"],
        "smart_signal_avg_fixed_wait": rich["avg_fixed_wait"],
        "wait_reduction_pct": rich["wait_reduction_pct"],
    }
