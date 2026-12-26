"""Run our PPO policy against an inspected external tournament Agent."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from src.official_environment import AGENTS, create_official_environment


def load_agent_class(agent_file: Path):
    agent_file = agent_file.resolve()
    sys.path.insert(0, str(agent_file.parent))
    spec = importlib.util.spec_from_file_location("external_agent", agent_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load external agent: {agent_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Agent


def main(args):
    from stable_baselines3 import PPO

    torch.manual_seed(args.seed)
    model = PPO.load(args.model, device=args.device)
    if tuple(model.observation_space.shape) != (6, 84, 84):
        raise ValueError(f"Our model is not official-pipeline compatible: {model.observation_space}")
    Agent = load_agent_class(args.external_agent)
    env = create_official_environment(render_mode="human" if args.render else None)
    observations, _ = env.reset(seed=args.seed)
    our_role = args.our_role
    opponent_role = AGENTS[1] if our_role == AGENTS[0] else AGENTS[0]
    external = Agent(env)
    reset = getattr(external, "reset", None)
    if reset is not None:
        reset()
    scores = {agent: 0.0 for agent in AGENTS}
    action_counts = {agent: Counter() for agent in AGENTS}
    steps = 0
    try:
        while env.agents and steps < args.max_steps:
            our_action, _ = model.predict(
                observations[our_role], deterministic=args.deterministic
            )
            our_action = int(np.asarray(our_action).item())
            try:
                external_action = int(
                    external.get_action(
                        observations[opponent_role], agent_id=opponent_role
                    )
                )
            except TypeError:
                external_action = int(external.get_action(observations[opponent_role]))
            actions = {our_role: our_action, opponent_role: external_action}
            for role, action in actions.items():
                action_counts[role][action] += 1
            observations, rewards, terminations, truncations, _ = env.step(actions)
            for role, reward in rewards.items():
                scores[role] += float(reward)
            observe_reward = getattr(external, "observe_reward", None)
            if observe_reward is not None:
                observe_reward(float(rewards.get(opponent_role, 0.0)))
            steps += 1
            if all(
                terminations.get(role, False) or truncations.get(role, False)
                for role in AGENTS
            ):
                break
    finally:
        env.close()
    print(
        f"steps={steps} our_role={our_role} our_score={scores[our_role]:+.0f} "
        f"external_score={scores[opponent_role]:+.0f}"
    )
    print(f"our actions={dict(sorted(action_counts[our_role].items()))}")
    print(f"external actions={dict(sorted(action_counts[opponent_role].items()))}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--our-role", choices=AGENTS, default="second_0")
    parser.add_argument("--external-agent", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=82_626)
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--render", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
