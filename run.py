import argparse
from contextlib import closing
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure

from dance_env import MicrobanDanceEnv
from kpop_env import MicrobanKpopEnv
from microban_env import URDF, MicrobanEnv
from mocap_env import MicrobanMocapEnv
from motto_long_env import MicrobanMottoLongEnv


MOCAP_TASKS = {"motto": MicrobanMocapEnv, "motto-long": MicrobanMottoLongEnv}
DANCE_TASKS = {"dance": MicrobanDanceEnv, "kpop": MicrobanKpopEnv, **MOCAP_TASKS}


def build_env(args, **kwargs):
    if args.task in MOCAP_TASKS:
        return MOCAP_TASKS[args.task](assist=args.assist, **kwargs)
    if args.task in DANCE_TASKS:
        return DANCE_TASKS[args.task](**kwargs)
    return MicrobanEnv(target_speed=args.target_speed, **kwargs)


def check(args):
    urdf = mujoco.MjModel.from_xml_string(URDF.read_text(encoding="utf-8"))
    with closing(build_env(args)) as env:
        urdf_joints = {urdf.joint(index).name for index in range(urdf.njnt)}
        if urdf_joints != set(env.joint_names) or len(urdf_joints) != 19:
            raise RuntimeError("The URDF and MJCF do not have the same 19 driven joints")
        check_env(env)
        env.action_space.seed(args.seed)
        observation, _ = env.reset(seed=args.seed)
        for _ in range(300):
            observation, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            if not np.isfinite(observation).all() or not np.isfinite(reward):
                raise RuntimeError("Simulation produced a non-finite result")
            if any(warning.number for warning in env.data.warning):
                raise RuntimeError("MuJoCo reported a warning during rollout")
            if terminated or truncated:
                env.reset()
        print(f"MuJoCo {mujoco.__version__}, Gymnasium {gym.__version__}, "
              f"SB3 {stable_baselines3.__version__}, PyTorch {torch.__version__}")
        print(f"URDF: {urdf.njnt} joints | MJCF: {env.model.nmesh} meshes | "
              f"actions: {env.action_space.shape[0]} | observations: {observation.size} | "
              f"control: {1 / env.dt:g} Hz")
        print("Gymnasium API and 300 headless simulation steps passed.")

    if args.render:
        with closing(build_env(args, render_mode="rgb_array")) as env:
            env.reset(seed=args.seed)
            frame = env.render()
            if frame.shape != (480, 640, 3) or frame.dtype != np.uint8 or frame.std() == 0:
                raise RuntimeError("MuJoCo did not render a valid 640 by 480 RGB image")
            print("OpenGL RGB rendering passed.")


def train(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    monitor_dir = args.output / "monitor"
    is_dance = args.task in DANCE_TASKS
    env_class = DANCE_TASKS.get(args.task, MicrobanEnv)
    if args.task in MOCAP_TASKS:
        env_kwargs = {"assist": args.assist}
    else:
        env_kwargs = {"disturbances": True} if is_dance else {"target_speed": args.target_speed}
    checkpoint = None
    if args.checkpoint_every:
        checkpoint = CheckpointCallback(
            save_freq=max(1, args.checkpoint_every // args.envs),
            save_path=str(args.output / "checkpoints"),
            name_prefix="policy",
        )
    with closing(make_vec_env(
        env_class,
        n_envs=args.envs,
        seed=args.seed,
        env_kwargs=env_kwargs,
        monitor_dir=str(monitor_dir),
        monitor_kwargs={"info_keywords": ("x_position", "y_position")},
    )) as env:
        if args.resume is not None:
            model = PPO.load(args.resume, env=env, device="cpu", seed=args.seed)
            print(f"Resuming {args.resume} at {model.num_timesteps:,} steps")
        else:
            model = PPO(
                "MlpPolicy", env, seed=args.seed, device="cpu",
                n_steps=512, batch_size=128, n_epochs=8, gamma=0.99,
                policy_kwargs={"log_std_init": -1.6 if is_dance else -0.7},
            )
        model.set_logger(configure(str(args.output), ["stdout", "csv"]))
        model.learn(total_timesteps=args.steps, callback=checkpoint, reset_num_timesteps=args.resume is None)
        model.save(args.output / "policy.zip")
        print(f"Saved {args.output / 'policy.zip'} ({model.num_timesteps:,} steps)")


def evaluate(args):
    torch.set_num_threads(1)
    model = PPO.load(args.policy, device="cpu") if args.policy else None
    render_mode = "human" if args.render else None
    returns = []
    distances = []
    falls = []
    with closing(build_env(args, render_mode=render_mode)) as env:
        zero_action = np.zeros(env.action_space.shape, np.float32)
        for episode in range(args.episodes):
            observation, _ = env.reset(seed=args.seed + episode)
            total_reward = 0.0
            arm_errors = []
            for step in range(1, env.episode_steps + 1):
                action = zero_action if model is None else model.predict(observation, deterministic=True)[0]
                observation, reward, terminated, truncated, info = env.step(action)
                if args.render and not env.viewer_is_running:
                    return
                total_reward += reward
                if "arm_error_deg" in info:
                    arm_errors.append(info["arm_error_deg"])
                if terminated or truncated:
                    break
            distance = info["x_position"]
            returns.append(total_reward)
            distances.append(distance)
            falls.append(terminated)
            status = "fell" if terminated else "time limit"
            tracking = f", mean arm error={np.mean(arm_errors):.1f} deg" if arm_errors else ""
            print(f"Episode {episode + 1}: {status}, {step * env.dt:.2f} s, "
                  f"x={distance:+.3f} m, y={info['y_position']:+.3f} m, return={total_reward:.1f}{tracking}")
    print(f"Mean return {np.mean(returns):.1f} | mean forward distance {np.mean(distances):+.3f} m | "
          f"falls {sum(falls)}/{args.episodes}")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description="Microban MuJoCo PPO training and evaluation")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("--task", choices=("walk", *DANCE_TASKS), default="walk")
    common.add_argument("--target-speed", type=float, default=0.18, help="walking target in m/s")
    common.add_argument("--assist", type=float, default=1.0, help="virtual pelvis support for Motto, from 0 to 1")
    commands = parser.add_subparsers(dest="command", required=True)

    check_parser = commands.add_parser("check", parents=[common], help="verify the model and environment")
    check_parser.add_argument("--render", action="store_true", help="also test OpenGL RGB rendering")
    check_parser.set_defaults(run=check)

    train_parser = commands.add_parser("train", parents=[common], help="train or resume a CPU PPO policy")
    train_parser.add_argument("--steps", type=positive_int, default=1_000_000, help="additional training time steps")
    train_parser.add_argument("--envs", type=positive_int, default=4)
    train_parser.add_argument("--output", type=Path, default=Path("runs/ppo"))
    train_parser.add_argument("--checkpoint-every", type=positive_int, help="save every N time steps")
    train_parser.add_argument("--resume", type=Path, help="start from an existing PPO policy.zip and optimizer")
    train_parser.set_defaults(run=train)

    eval_parser = commands.add_parser("eval", parents=[common], help="evaluate PPO or the reference motion")
    eval_parser.add_argument("--policy", type=Path, help="PPO policy.zip; defaults to zero residual action")
    eval_parser.add_argument("--episodes", type=positive_int, default=3)
    eval_parser.add_argument("--render", action="store_true", help="open the interactive MuJoCo viewer")
    eval_parser.set_defaults(run=evaluate)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
