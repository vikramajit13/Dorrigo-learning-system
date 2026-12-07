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
from dorrigo_learning.foundations.multiclass import multiclass_cross_entropy_with_logits

class Evaluation(TypedDict):
    mce: float
    bce: float
    predictions: list[float]
    classification_accuracy: float
    within_0_2: bool


# class HistoryEntry(TypedDict):
#     step: int
#     mce: float
#     bce: float


# class HistoryEntry(TypedDict):
#     step: int
#     mse: float
    
class HistoryEntry(TypedDict):
    step: int
    train_ce: float
    val_ce: float
    train_accuracy: float
    val_accuracy: float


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



# def evaluate(model: MLP, data_set: list[Sample]) -> Evaluation:
#     inputs = [x for x, _ in data_set]
#     targets = [y for _, y in data_set]

#     logits = [model(x) for x in inputs]
#     probabilities = [z.sigmoid() for z in logits]

#     mce_loss = mse(probabilities, targets)
#     bce_loss = binary_cross_entropy_with_logits(logits, targets)

#     floats = [p.data for p in probabilities]

#     accuracy = sum(
#         int((p >= 0.5) == (target == 1.0))
#         for p, target in zip(floats, targets)
#     ) / len(targets)

#     return {
#         "mce": mce_loss.data,
#         "bce": bce_loss.data,
#         "predictions": floats,
#         "classification_accuracy": accuracy,
#         "within_0_2": all(
#             abs(p - target) < 0.2
#             for p, target in zip(floats, targets)
#         ),
#     }


class Evaluation(TypedDict):
    cross_entropy: float
    accuracy: float
    predictions: list[int]


def evaluate(
    model: MLP,
    dataset: list[Sample],
) -> Evaluation:

    if not dataset:
        raise ValueError("Evaluation dataset cannot be empty")

    inputs = [x for x, _ in dataset]
    targets = [y for _, y in dataset]

    # Each prediction contains 3 logits
    batch_logits = [model(x) for x in inputs]

    loss = multiclass_cross_entropy_with_logits(
        batch_logits,
        targets,
    )

    # Argmax of logits = argmax of softmax probabilities
    predictions = [
        max(
            range(len(row)),
            key=lambda j: row[j].data,
        )
        for row in batch_logits
    ]

    accuracy = sum(
        int(pred == target)
        for pred, target in zip(predictions, targets)
    ) / len(targets)

    return {
        "cross_entropy": loss.data,
        "accuracy": accuracy,
        "predictions": predictions,
    }

    
# def train_full_batch(
#     model: MLP,
#     *,
#     steps: int,
#     learning_rate: float,
#     log_every: int = 500,
#     lossType: str = "mse"  # or "bce"
# ) -> list[HistoryEntry]:

#     if steps <= 0 or log_every <= 0 or learning_rate <= 0:
#         raise ValueError(
#             "steps, log_every, and learning_rate must be positive"
#         )

#     history: list[HistoryEntry] = []

#     inputs = [x for x, _ in XOR_DATA]
#     targets = [y for _, y in XOR_DATA]

#     # Record the initial model performance
#     initial_predictions = [model(x)[0] for x in inputs]
#     if lossType == "mse":
#         initial_loss = mse(initial_predictions, targets)
#     elif lossType == "bce":
#         initial_loss = binary_cross_entropy_with_logits(initial_predictions, targets)

#     history.append({"step": 0, "mse": initial_loss.data if lossType == "mse" else None,
#                     "bce": initial_loss.data if lossType == "bce" else None})

#     for step in range(1, steps + 1):

#         # Forward pass
#         predictions = [model(x)[0] for x in inputs]

#         if lossType == "mse":
#             # Compute loss
#             loss = mse(predictions, targets)

#         elif lossType == "bce":
#             # Compute loss
#             loss = binary_cross_entropy_with_logits(predictions, targets)

#         # Backward pass
#         loss.backward()

#         # Update parameters
#         sgd_step(model.parameters(), learning_rate)

#         # Evaluate the UPDATED model
#         if step % log_every == 0 or step == steps:

#             updated_predictions = [
#                 model(x)[0] for x in inputs
#             ]

#             if lossType == "mse":
#                 updated_loss = mse(updated_predictions, targets)
#             elif lossType == "bce":
#                 updated_loss = binary_cross_entropy_with_logits(updated_predictions, targets)

#             history.append({
#                 "step": step,
#                 "mse": updated_loss.data if lossType == "mse" else None,
#                 "bce": updated_loss.data if lossType == "bce" else None,
#             })

#     return history


import random

Sample = tuple[tuple[float, float], int]


def make_dataset(
    n_per_class: int,
    seed: int,
    noise: float = 0.30,
) -> list[Sample]:
    """Generate a reproducible 3-class dataset."""

    if n_per_class < 1 or noise <= 0:
        raise ValueError("Invalid dataset parameters")

    rng = random.Random(seed)

    centers = [
        (-1.0, -1.0),  # Class 0
        (1.0, -1.0),   # Class 1
        (0.0, 1.0),    # Class 2
    ]

    dataset: list[Sample] = []

    for label, (cx, cy) in enumerate(centers):
        for _ in range(n_per_class):
            x1 = rng.gauss(cx, noise)
            x2 = rng.gauss(cy, noise)

            dataset.append(((x1, x2), label))

    rng.shuffle(dataset)
    return dataset



def train_full_batch(
    model,
    train_data,
    val_data,
    *,
    steps: int,
    learning_rate: float,
    log_every: int = 100,
):
    inputs = [x for x, _ in train_data]
    targets = [y for _, y in train_data]

    history: list[HistoryEntry] = []

    def record_metrics(step: int) -> None:
        train_metrics = evaluate(model, train_data)
        val_metrics = evaluate(model, val_data)

        history.append({
            "step": step,
            "train_ce": train_metrics["cross_entropy"],
            "val_ce": val_metrics["cross_entropy"],
            "train_accuracy": train_metrics["accuracy"],
            "val_accuracy": val_metrics["accuracy"],
        })

    record_metrics(0)



    for step in range(1, steps + 1):

        # 1. Forward pass
        # Each prediction contains 3 Value logits
        batch_logits = [
            model(x) for x in inputs
        ]

        # 2. Multiclass cross-entropy
        # TODO: compute one scalar loss
        loss = multiclass_cross_entropy_with_logits(batch_logits, targets)

        # 3. Backpropagation
        # TODO: compute gradients
        loss.backward()

        # 4. Update model parameters
        # TODO: SGD step
        sgd_step(model.parameters(), learning_rate)

        # 5. Log the UPDATED model's metrics
        # TODO: record training and validation
        # performance periodically
        if step % log_every == 0 or step == steps:
            record_metrics(step)

    return history




def run_one(*, activation: str, seed: int, steps: int, lr: float, lossType: str) -> Report:
    model = MLP(
        [2, 8, 3],
        hidden_activation=activation,
        output_activation="linear",
        seed=seed,
    )
    train_data = make_dataset(
        n_per_class=30,
        seed=11,
        noise=0.30,
    )

    val_data = make_dataset(
        n_per_class=15,
        seed=99,
        noise=0.30,
    )
    before = evaluate(model, data_set=train_data)
    history = train_full_batch(
        model, data_set=train_data, val_data=val_data, steps=steps, learning_rate=lr, log_every=100
    )
    after = evaluate(model, data_set=train_data)
    return {
        "activation": activation,
        "seed": seed,
        "architecture": [2, 8, 3],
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
            report = run_one(activation=activation, seed=seed, steps=args.steps, lr=args.lr, lossType="mce")
            before = report["before"]
            after = report["after"]
            print(f"  Initial MCE: {before['mce']:.6f}")
            print(f"  Final MCE:   {after['mce']:.6f}")
            print(f"  Accuracy:    {after['classification_accuracy']:.0%}")
            for (x, y), prediction in zip(XOR_DATA, after["predictions"]):
                print(f"  x={x}  expected={y:.0f}  predicted={prediction:.4f}")
            report_file = results_path / f"xor_{activation}_seed_{seed}_mce.json"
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
