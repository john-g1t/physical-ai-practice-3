"""Проверить метаданные и декодирование примера LeRobot."""

import argparse
from pathlib import Path

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("episodes", type=int)
    args = parser.parse_args()

    dataset = LeRobotDataset(
        repo_id="local/practice3", root=args.root, video_backend="torchcodec"
    )
    sample = dataset[0]
    image = sample["observation.images.front"]
    print(f"{args.root}: episodes={dataset.meta.total_episodes}, frames={len(dataset)}, fps={dataset.meta.fps}")
    print(f"keys: {sorted(sample)}")
    assert dataset.meta.info["codebase_version"] == "v3.0"
    assert dataset.meta.total_episodes == args.episodes
    assert dataset.meta.fps == 20
    assert tuple(image.shape) == (3, 84, 84)
    assert image.dtype == torch.float32 and 0 <= image.min() <= image.max() <= 1
    for key in ("observation.state", "action"):
        assert tuple(sample[key].shape) == (8,)
        assert sample[key].dtype == torch.float32
    print(f"image={tuple(image.shape)} {image.dtype}, action={tuple(sample['action'].shape)}")


if __name__ == "__main__":
    main()
