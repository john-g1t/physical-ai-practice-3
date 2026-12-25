"""Обучение BC-модели (CNN + MLP) на LeRobotDataset v3.0.

Запуск:
    python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_1k --epochs 100 --batch_size 64 --lr 1e-4
    python3 train_bc.py --train_dir dataset/train_10k --eval_dir dataset/eval --exp_name bc_10k --epochs 100 --batch_size 64 --lr 1e-4
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from model import BCPolicy


def train_step(model, optimizer, obs_batch, action_batch, *, bf16=False):
    """Один шаг обучения BC (см. Урок 5).

    TODO: реализуйте классический цикл PyTorch из 5 шагов:
      1) обнулите градиенты (``optimizer.zero_grad``);
      2) прямой проход: ``pred = model(obs_batch)``;
      3) посчитайте MSE-loss между ``pred`` и ``action_batch``;
      4) обратный проход (``loss.backward``);
      5) шаг оптимизатора (``optimizer.step``).
    Верните значение loss как число (``loss.item()``).
    """
    optimizer.zero_grad()
    with torch.autocast(device_type=obs_batch.device.type, dtype=torch.bfloat16, enabled=bf16):
        prediction = model(obs_batch)
        loss = nn.functional.mse_loss(prediction, action_batch)
    loss.backward()
    optimizer.step()
    return loss.item()


def parse_args():
    parser = argparse.ArgumentParser(description="Обучение BC-модели")
    parser.add_argument("--train_dir", type=str, required=True,
                        help="Корень тренировочного LeRobotDataset")
    parser.add_argument("--eval_dir", type=str, required=True,
                        help="Корень eval LeRobotDataset")
    parser.add_argument("--exp_name", type=str, required=True,
                        help="Название эксперимента (bc_1k, bc_10k)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache_video", action="store_true",
                        help="Декодировать видео один раз и хранить кадры в памяти GPU")
    parser.add_argument("--bf16", action="store_true",
                        help="Использовать смешанную точность BF16 на совместимой GPU")
    return parser.parse_args()


class EpisodeDataset(Dataset):
    """Ленивая обёртка над LeRobotDataset: один кадр = одна пара (obs, action)."""

    def __init__(self, data_dir: str):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.dataset = LeRobotDataset(
            repo_id="local/practice3",
            root=data_dir,
            video_backend="torchcodec",
        )
        print(
            f"Loaded {self.dataset.meta.total_episodes} episodes, "
            f"{len(self)} steps from {data_dir}"
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        obs = sample["observation.images.front"].to(torch.float32)
        action = sample["action"].to(torch.float32)
        return obs, action


def cache_video(dataset, device):
    """Декодировать кадры в порядке эпизодов и проверить соответствие LeRobot."""
    from torchcodec.decoders import VideoDecoder

    source = dataset.dataset
    key = "observation.images.front"
    paths = dict.fromkeys(
        source.root / source.meta.get_video_file_path(episode, key)
        for episode in range(source.meta.total_episodes)
    )
    images = torch.empty((len(dataset), 3, 84, 84), device=device, dtype=torch.uint8)
    offset = 0
    for path in paths:
        decoder = VideoDecoder(str(path))
        for start in range(0, len(decoder), 1024):
            frames = decoder[start:start + 1024]
            images[offset:offset + len(frames)].copy_(frames)
            offset += len(frames)
    if offset != len(dataset):
        raise ValueError(f"Количество кадров видео ({offset}) отличается от размера датасета ({len(dataset)})")

    actions = torch.stack(source.hf_dataset[:]["action"]).to(device)
    for index in np.linspace(0, len(dataset) - 1, num=min(17, len(dataset)), dtype=int):
        image, action = dataset[int(index)]
        torch.testing.assert_close(images[index].cpu().float() / 255, image)
        torch.testing.assert_close(actions[index].cpu(), action)
    print(f"Cached {offset} video frames on {device}")
    return TensorDataset(images, actions)


def cached_batches(dataset, batch_size, *, shuffle):
    sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    return DataLoader(dataset, batch_size=None,
                      sampler=BatchSampler(sampler, batch_size, drop_last=shuffle))


def prepare_images(images, device):
    if images.dtype == torch.uint8:
        return images.to(device=device, dtype=torch.float32, memory_format=torch.channels_last).div_(255)
    return images.to(device)


def evaluate(model, eval_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for obs, actions in eval_loader:
            obs, actions = prepare_images(obs, device), actions.to(device)
            pred = model(obs)
            loss = criterion(pred, actions)
            total_loss += loss.item()
            n_batches += 1
    return total_loss / max(n_batches, 1)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if args.bf16 and (device != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("--bf16 требует совместимую CUDA GPU")
    if args.bf16:
        torch.backends.cudnn.benchmark = True

    train_dataset = EpisodeDataset(args.train_dir)
    eval_dataset = EpisodeDataset(args.eval_dir)

    model = BCPolicy(action_dim=8).to(device)
    if args.cache_video:
        if device != "cuda":
            raise RuntimeError("--cache_video требует CUDA")
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        model = model.to(memory_format=torch.channels_last)
        train_loader = cached_batches(cache_video(train_dataset, device), args.batch_size, shuffle=True)
        eval_loader = cached_batches(cache_video(eval_dataset, device), args.batch_size, shuffle=False)
    else:
        pin = (device == "cuda")
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=pin, drop_last=True,
        )
        eval_loader = DataLoader(
            eval_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=pin,
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=True if args.bf16 else None)
    criterion = nn.MSELoss()

    log_dir = os.path.join("logs", args.exp_name)
    ckpt_dir = os.path.join("logs", args.exp_name, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    best_eval_loss = float("inf")
    best_epoch = 0

    print(f"\nОбучение: {args.exp_name}")
    print(f"  Train: {len(train_dataset)} steps | Eval: {len(eval_dataset)} steps")
    print(f"  Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
    print()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        model.train()
        train_loss_sum = 0.0
        n_batches = 0
        for obs, actions in train_loader:
            obs, actions = prepare_images(obs, device), actions.to(device)
            loss_value = train_step(model, optimizer, obs, actions, bf16=args.bf16)
            train_loss_sum += loss_value
            n_batches += 1

        train_loss = train_loss_sum / max(n_batches, 1)
        eval_loss = evaluate(model, eval_loader, criterion, device)

        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("eval/loss", eval_loss, epoch)

        if eval_loss < best_eval_loss:
            best_eval_loss = eval_loss
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "eval_loss": eval_loss,
                "train_loss": train_loss,
            }, os.path.join(ckpt_dir, "best.pt"))

        elapsed = time.time() - t0
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"train_loss: {train_loss:.4f} | eval_loss: {eval_loss:.4f} | "
              f"{elapsed:.0f}s")

    torch.save({
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "eval_loss": eval_loss,
        "train_loss": train_loss,
    }, os.path.join(ckpt_dir, "last.pt"))

    writer.close()

    print()
    print(f"Checkpoint saved: {ckpt_dir}/last.pt")
    print(f"Best checkpoint: {ckpt_dir}/best.pt (epoch {best_epoch}, eval_loss={best_eval_loss:.4f})")


if __name__ == "__main__":
    main()
