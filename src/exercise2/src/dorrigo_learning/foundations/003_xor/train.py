"""Exercise 003: Train an MLP on XOR and compare against a linear baseline.

Implement train_full_batch. All logging, CLI parsing, comparison and JSON output
are supplied so you can focus on the training algorithm.

Run from the repository root:
    python experiments/003_xor/train.py --seed 11 --steps 3000 --lr 0.05
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TypedDict

from dorrigo_learning.foundations.nn import MLP
from dorrigo_learning.foundations.optim import mse, sgd_step
from dorrigo_learning.foundations.classification import binary_cross_entropy_with_logits

class Evaluation(TypedDict):
    mse: float
    bce: float
    predictions: list[float]
    classification_accuracy: float
    within_0_2: bool


class HistoryEntry(TypedDict):
    step: int
    mse: float
    bce: float


class HistoryEntry(TypedDict):
    step: int
    mse: float


class Report(TypedDict):
    activation: str
    seed: int
    architecture: list[int]
    steps: int
    learning_rate: float
    before: Evaluation
    after: Evaluation
    history: list[HistoryEntry]


XOR_DATA: tuple[tuple[tuple[float, float], float], ...] = (
    ((0.0, 0.0), 0.0),
    ((0.0, 1.0), 1.0),
    ((1.0, 0.0), 1.0),
    ((1.0, 1.0), 0.0),
)



def evaluate(model: MLP) -> Evaluation:
    inputs = [x for x, _ in XOR_DATA]
    targets = [y for _, y in XOR_DATA]

    logits = [model(x)[0] for x in inputs]
    probabilities = [z.sigmoid() for z in logits]

    mse_loss = mse(probabilities, targets)
    bce_loss = binary_cross_entropy_with_logits(
        logits, targets
    )

    floats = [p.data for p in probabilities]

    accuracy = sum(
        int((p >= 0.5) == (target == 1.0))
        for p, target in zip(floats, targets)
    ) / len(targets)

    return {
        "mse": mse_loss.data,
        "bce": bce_loss.data,
        "predictions": floats,
        "classification_accuracy": accuracy,
        "within_0_2": all(
            abs(p - target) < 0.2
            for p, target in zip(floats, targets)
        ),
    }


    
def train_full_batch(
    model: MLP,
    *,
    steps: int,
    learning_rate: float,
    log_every: int = 500,
    lossType: str = "mse"  # or "bce"
) -> list[HistoryEntry]:

    if steps <= 0 or log_every <= 0 or learning_rate <= 0:
        raise ValueError(
            "steps, log_every, and learning_rate must be positive"
        )

    history: list[HistoryEntry] = []

    inputs = [x for x, _ in XOR_DATA]
    targets = [y for _, y in XOR_DATA]

    # Record the initial model performance
    initial_predictions = [model(x)[0] for x in inputs]
    if lossType == "mse":
        initial_loss = mse(initial_predictions, targets)
    elif lossType == "bce":
        initial_loss = binary_cross_entropy_with_logits(initial_predictions, targets)

    history.append({"step": 0, "mse": initial_loss.data if lossType == "mse" else None,
                    "bce": initial_loss.data if lossType == "bce" else None})

    for step in range(1, steps + 1):

        # Forward pass
        predictions = [model(x)[0] for x in inputs]

        if lossType == "mse":
            # Compute loss
            loss = mse(predictions, targets)

        elif lossType == "bce":
            # Compute loss
            loss = binary_cross_entropy_with_logits(predictions, targets)

        # Backward pass
        loss.backward()

        # Update parameters
        sgd_step(model.parameters(), learning_rate)

        # Evaluate the UPDATED model
        if step % log_every == 0 or step == steps:

            updated_predictions = [
                model(x)[0] for x in inputs
            ]

            if lossType == "mse":
                updated_loss = mse(updated_predictions, targets)
            elif lossType == "bce":
                updated_loss = binary_cross_entropy_with_logits(updated_predictions, targets)

            history.append({
                "step": step,
                "mse": updated_loss.data if lossType == "mse" else None,
                "bce": updated_loss.data if lossType == "bce" else None,
            })

    return history



def run_one(*, activation: str, seed: int, steps: int, lr: float, lossType: str) -> Report:
    model = MLP(
        [2, 4, 1],
        hidden_activation=activation,
        output_activation="linear",
        seed=seed,
    )
    before = evaluate(model, lossType=lossType)
    history = train_full_batch(
        model, steps=steps, learning_rate=lr, log_every=max(1, steps // 6), lossType=lossType
    )
    after = evaluate(model, lossType=lossType)
    return {
        "activation": activation,
        "seed": seed,
        "architecture": [2, 4, 1],
        "steps": steps,
        "learning_rate": lr,
        "before": before,
        "after": after,
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--seeds", type=str, default=None,
        help="Optional comma-separated list, e.g. 11,42,7",
    )
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=0.05)
    args = parser.parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",")] if args.seeds else [args.seed]
    if not seeds:
        parser.error("at least one seed is required")

    results_path = Path(__file__).resolve().parent / "results"
    results_path.mkdir(exist_ok=True)

    for seed in seeds:
        for activation in ("relu", "linear"):
            print(f"\nTraining {activation} network (seed={seed})")
            report = run_one(activation=activation, seed=seed, steps=args.steps, lr=args.lr, lossType="mse")
            before = report["before"]
            after = report["after"]
            print(f"  Initial MSE: {before['mse']:.6f}")
            print(f"  Final MSE:   {after['mse']:.6f}")
            print(f"  Accuracy:    {after['classification_accuracy']:.0%}")
            for (x, y), prediction in zip(XOR_DATA, after["predictions"]):
                print(f"  x={x}  expected={y:.0f}  predicted={prediction:.4f}")
            report_file = results_path / f"xor_{activation}_seed_{seed}_mse.json"
            report_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            report_bce = run_one(activation=activation, seed=seed, steps=args.steps, lr=args.lr, lossType="bce")
            before_bce = report_bce["before"]
            after_bce = report_bce["after"]
            print(f"  Initial BCE: {before_bce['bce']:.6f}")
            print(f"  Final BCE:   {after_bce['bce']:.6f}")
            print(f"  Accuracy:    {after_bce['classification_accuracy']:.0%}")
            for (x, y), prediction in zip(XOR_DATA, after_bce["predictions"]):
                print(f"  x={x}  expected={y:.0f}  predicted={prediction:.4f}")
            report_file_bce = results_path / f"xor_{activation}_seed_{seed}_bce.json"
            report_file_bce.write_text(json.dumps(report_bce, indent=2) + "\n", encoding="utf-8")
            print(f"  Saved: {report_file_bce}")


if __name__ == "__main__":
    main()
