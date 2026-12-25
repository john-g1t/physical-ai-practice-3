"""Показать кадры демонстрации и соответствующие действия."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    with np.load(args.episode) as episode:
        observations = episode["obs"]
        actions = episode["actions"]
        print(f"obs: {observations.shape} {observations.dtype}")
        print(f"actions: {actions.shape} {actions.dtype}")
        print(f"dones: {episode['dones'].shape}; success: {int(episode['success'])}")

    if not len(observations) or len(observations) != len(actions):
        parser.error("Нужен непустой эпизод с одним действием на кадр")

    steps = [step for step in (0, 10, 20, 30) if step < len(observations)]
    if steps[-1] != len(observations) - 1 and len(steps) < 4:
        steps.append(len(observations) - 1)

    figure, axes = plt.subplots(1, len(steps), figsize=(3 * len(steps), 3.5), squeeze=False)
    for axis, step in zip(axes[0], steps, strict=True):
        values = [f"{value:+.3f}" for value in actions[step]]
        print(f"Шаг {step}: {' '.join(values)}")
        axis.imshow(observations[step])
        axis.set_title(f"Шаг {step}")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_xlabel(" ".join(values[:4]) + "\n" + " ".join(values[4:]), fontfamily="monospace")

    figure.tight_layout()
    if args.output is None:
        plt.show()
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.output, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
