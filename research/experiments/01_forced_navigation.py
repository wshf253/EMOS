"""Run one Task 3 navigation trial from the EMOS root without an LLM."""

import argparse
import json
import random
from pathlib import Path

import numpy as np

CONFIG = "benchmark/multi_agent/config_fetch_stretch_man.yaml"


def position(robot):
    return np.asarray(robot.base_pos, dtype=float).copy()


def distance(a, b):
    """Horizontal distance in metres, ignoring vertical separation."""
    return float(np.linalg.norm((a - b)[[0, 2]]))


def navigate(env, agent_id, target_id, max_steps):
    robot = env.sim.get_agent_data(agent_id).articulated_agent
    problem = env.task.pddl_problem
    name = f"any_targets|{target_id}"
    # OracleNavAction reserves zero for no action.
    for index, entity in enumerate(problem.get_ordered_entities_list(), start=1):
        if entity.name == name:
            break
    else:
        raise ValueError(f"Missing PDDL entity {name}")

    target = np.asarray(problem.sim_info.get_entity_pos(entity), dtype=float).copy()
    key = f"agent_{agent_id}_oracle_nav_action"
    nav = env.task.actions[key]
    start = previous = position(robot)
    length = 0.0
    reason = "TIMEOUT"
    print(f"{key} -> {name} (index {index}), start={start}, target={target}")

    for step in range(1, max_steps + 1):
        env.step({
            "action": key,
            "action_args": {
                key: np.array([index], dtype=np.float32),
                # RearrangeTask treats missing stop votes as all([]) == True.
                "agent_0_rearrange_stop": [0.0],
                "agent_1_rearrange_stop": [0.0],
            },
        })
        current = position(robot)
        length += distance(previous, current)
        previous = current
        if step % 10 == 0:
            print(f"Step {step}: {distance(current, target):.3f} m to object")
        if nav.skill_done:
            reason = "SUCCESS"
            break
        if env.episode_over:
            reason = "EPISODE_TERMINATED"
            break

    return {
        "episode_id": int(env.current_episode.episode_id),
        "scene_id": env.current_episode.scene_id,
        "agent_id": agent_id,
        "robot": type(robot).__name__,
        "target_id": target_id,
        "target_name": name,
        "nav_success": reason == "SUCCESS",
        "nav_steps": step,
        "initial_distance": distance(start, target),
        "final_distance": distance(current, target),
        "path_length": length,
        "start_position": start.tolist(),
        "final_position": current.tolist(),
        "final_rotation": float(robot.base_rot),
        "object_position": target.tolist(),
        "object_height": float(target[1]),
        "termination_reason": reason,
    }


def run_trial(episode_id, agent_id, target_id, max_steps):
    import habitat
    from habitat.config.default import get_config

    random.seed(42)
    np.random.seed(42)
    config = get_config(CONFIG, overrides=[
        "habitat.seed=42",
        "habitat.environment.iterator_options.shuffle=False",
    ])
    with habitat.Env(config=config) as env:
        episodes = [ep for ep in env.episodes if str(ep.episode_id) == str(episode_id)]
        if len(episodes) != 1:
            raise ValueError(f"Expected one episode {episode_id}, found {len(episodes)}")
        env.current_episode = episodes[0]
        env.reset()
        return navigate(env, agent_id, target_id, max_steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--agent", type=int, choices=[0, 1], default=0)
    parser.add_argument("--target", type=int, choices=[0, 1], default=0)
    parser.add_argument("--max-steps", type=int, default=300)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")

    result = run_trial(args.episode, args.agent, args.target, args.max_steps)
    directory = Path("research/results/navigation")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"ep{args.episode}_agent{args.agent}_target{args.target}.json"
    payload = json.dumps(result, indent=2, allow_nan=False)
    path.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    print("Saved:", path)


if __name__ == "__main__":
    main()
