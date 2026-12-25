"""Измерить MSE чекпоинтов на одном и том же датасете."""

import argparse
from pathlib import Path

import torch
from torch import nn

from inference import load_bc_policy
from train_bc import EpisodeDataset, cache_video, cached_batches, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", nargs="+", type=Path)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    evaluation = EpisodeDataset(str(args.dataset))
    batches = cached_batches(cache_video(evaluation, device), 64, shuffle=False)
    for path in args.checkpoint:
        policy = load_bc_policy(path, device)
        mse = evaluate(policy, batches, nn.MSELoss(), device)
        print(f"{path.as_posix()}: MSE={mse:.6f}")


if __name__ == "__main__":
    main()
