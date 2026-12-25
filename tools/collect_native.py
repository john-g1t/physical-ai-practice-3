"""Сбор кадров с нативным OpenGL и упаковка в LeRobot внутри Docker."""

import argparse
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def record(args):
    from collect_data import collect_episode, load_rl_policy
    from env import PandaPickCubeEnv

    args.raw.mkdir(parents=True, exist_ok=False)
    policy = load_rl_policy("checkpoints/rl_expert.pt", "cpu")
    env = PandaPickCubeEnv()
    rng = np.random.RandomState(args.seed)
    saved = attempts = steps = 0
    started = time.monotonic()
    try:
        while saved < args.episodes:
            frames, states, actions, _, success = collect_episode(env, policy, "cpu", rng.randint(0, 2**31))
            attempts += 1
            if not success:
                continue
            np.savez(args.raw / f"episode_{saved:05d}.npz", frames=frames, states=states, actions=actions)
            saved += 1
            steps += len(actions)
            if saved % 50 == 0 or saved == args.episodes:
                print(f"{saved}/{args.episodes} episodes, {attempts} attempts, {steps} frames", flush=True)
    finally:
        env.close()
    print(f"Recorded {saved} episodes in {time.monotonic() - started:.1f}s")


def encode(args):
    import av
    from datasets import disable_progress_bars

    from collect_data import LeRobotWriter

    av.logging.set_level(av.logging.ERROR)
    disable_progress_bars()
    paths = sorted(args.raw.glob("episode_*.npz"))
    if len(paths) != args.episodes:
        raise ValueError(f"Expected {args.episodes} recorded episodes, found {len(paths)}")
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(prefix="practice3-") as temporary:
        encoded = Path(temporary) / "dataset"
        writer = LeRobotWriter(str(encoded), streaming_encoding=True)
        try:
            for index, path in enumerate(paths, start=1):
                with np.load(path) as episode:
                    writer.add_episode(episode["frames"], episode["states"], episode["actions"])
                if index % 50 == 0 or index == len(paths):
                    print(f"Encoded {index}/{args.episodes} episodes", flush=True)
        finally:
            writer.finalize()
        shutil.copytree(encoded, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    record_parser = subcommands.add_parser("record")
    encode_parser = subcommands.add_parser("encode")
    for subcommand in (record_parser, encode_parser):
        subcommand.add_argument("raw", type=Path)
        subcommand.add_argument("episodes", type=int)
    record_parser.add_argument("--seed", type=int, required=True)
    encode_parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("The episode count must be positive")
    if args.command == "record":
        record(args)
    else:
        encode(args)


if __name__ == "__main__":
    main()
