"""Exercise 006: compare your tensor implementation with previous scalar work.

Run from repo root:
    python experiments/006_pytorch/train.py --device cpu --steps 400 --lr 0.1
    python experiments/006_pytorch/train.py --device auto --steps 400 --lr 0.1
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from src.exercise2.src.dorrigo_learning.tensors.vectorized import (
    TensorMLP,
    stable_cross_entropy,
    train_step,
)


def make_dataset(n_per_class: int, seed: int, noise: float = 0.30):
    """Match the three Gaussian clusters from Exercise 005."""
    if n_per_class <= 0 or noise <= 0:
        raise ValueError("Dataset parameters must be positive")
    rng = random.Random(seed)
    centers = [(-1.0, -1.0), (1.0, -1.0), (0.0, 1.0)]
    samples: list[tuple[tuple[float, float], int]] = []
    for label, (cx, cy) in enumerate(centers):
        for _ in range(n_per_class):
            samples.append(((rng.gauss(cx, noise), rng.gauss(cy, noise)), label))
    rng.shuffle(samples)
    return samples


def tensors_for(samples, device: torch.device):
    x = torch.tensor([sample[0] for sample in samples], dtype=torch.float32, device=device)
    y = torch.tensor([sample[1] for sample in samples], dtype=torch.long, device=device)
    return x, y


@torch.no_grad()
def evaluate(model: TensorMLP, x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    logits = model(x)
    return {
        "cross_entropy": float(stable_cross_entropy(logits, y).item()),
        "accuracy": float((logits.argmax(dim=1) == y).float().mean().item()),
    }


def get_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    available = torch.backends.mps.is_available()
    if choice == "mps" and not available:
        raise RuntimeError("MPS unavailable: try --device cpu or --device auto")
    if choice == "mps" or (choice == "auto" and available):
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "auto"), default="auto")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()
    if args.steps < 1 or args.log_every < 1:
        parser.error("steps and log-every must be positive")
    device = get_device(args.device)

    # Fixed data seeds allow fair comparisons across initialization seeds.
    train_x, train_y = tensors_for(make_dataset(30, seed=11), device)
    val_x, val_y = tensors_for(make_dataset(15, seed=99), device)

    model = TensorMLP(seed=args.seed).to(device)
    history: list[dict[str, float | int]] = []

    def record(step: int) -> None:
        tr = evaluate(model, train_x, train_y)
        va = evaluate(model, val_x, val_y)
        entry = {
            "step": step,
            "train_ce": tr["cross_entropy"],
            "train_accuracy": tr["accuracy"],
            "val_ce": va["cross_entropy"],
            "val_accuracy": va["accuracy"],
        }
        history.append(entry)
        print(f"step={step:4} train_CE={entry['train_ce']:.4f} "
              f"val_CE={entry['val_ce']:.4f} "
              f"train_acc={entry['train_accuracy']:.1%} "
              f"val_acc={entry['val_accuracy']:.1%}")

    record(0)
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        train_step(model, train_x, train_y, learning_rate=args.lr)
        if step % args.log_every == 0 or step == args.steps:
            record(step)
    if device.type == "mps":
        torch.mps.synchronize()  # Synchronize before recording elapsed time.
    seconds = time.perf_counter() - start

    output = {
        "exercise": "006_pytorch",
        "device": str(device),
        "seed": args.seed,
        "steps": args.steps,
        "lr": args.lr,
        "elapsed_seconds": seconds,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "history": history,
        "note": "Timing includes periodic evaluations and host/device sync; not an isolated GPU benchmark",
    }
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)
    result_file = results_dir / f"tensor_mlp_{device.type}_seed_{args.seed}.json"
    result_file.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {result_file}")


if __name__ == "__main__":
    main()
