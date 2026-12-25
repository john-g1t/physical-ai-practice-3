"""Построить графики train/eval MSE из журналов TensorBoard."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for run in args.run:
        log = EventAccumulator(str(run), size_guidance={"scalars": 0}).Reload()
        for tag, axis in zip(("train/loss", "eval/loss"), axes, strict=True):
            events = log.Scalars(tag)
            axis.plot([event.step for event in events], [event.value for event in events], label=run.name)
            axis.set_title(tag)
            axis.set_xlabel("Эпоха")
            axis.set_ylabel("MSE")
            axis.grid(alpha=0.25)

        train = log.Scalars("train/loss")
        evaluation = log.Scalars("eval/loss")
        best = min(evaluation, key=lambda event: event.value)
        print(f"{run.name}: epochs={evaluation[-1].step}, "
              f"final_train={train[-1].value:.6f}, final_eval={evaluation[-1].value:.6f}, "
              f"best_eval={best.value:.6f}, best_epoch={best.step}")

    for axis in axes:
        axis.legend()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
