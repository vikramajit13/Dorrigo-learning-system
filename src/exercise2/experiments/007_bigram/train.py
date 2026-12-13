"""Exercise 007: learn next-character prediction using count and neural bigrams.

From repository root after completing TODOs:
    python experiments/007_bigram/train.py --steps 600 --batch-size 128 --lr 0.3
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from dorrigo_learning.language.tokenizer import CharTokenizer
from dorrigo_learning.language.data import make_next_token_pairs, split_corpus
from dorrigo_learning.language.bigram import (
    NeuralBigram,
    count_bigrams,
    generate,
    mean_nll,
    smoothed_probabilities,
    train_step,
)


@torch.no_grad()
def evaluate(model: NeuralBigram, x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """Compute held-out cross-entropy and perplexity without tracking gradients."""
    logits = model(x)
    ce = float(F.cross_entropy(logits, y).item())
    return {"ce": ce, "perplexity": math.exp(ce)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=0.3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "corpus.txt",
    )
    args = parser.parse_args()
    if args.steps <= 0 or args.batch_size <= 0 or args.log_every <= 0:
        parser.error("steps, batch-size, and log-every must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be finite and positive")

    torch.manual_seed(args.seed)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    corpus = args.corpus.read_text(encoding="utf-8")
    tokenizer = CharTokenizer(corpus)
    train_text, val_text = split_corpus(corpus, train_fraction=0.9)
    train_x, train_y = make_next_token_pairs(tokenizer.encode(train_text))
    val_x, val_y = make_next_token_pairs(tokenizer.encode(val_text))
    vocab_size = tokenizer.vocab_size

    counts = count_bigrams(train_x, train_y, vocab_size)
    probabilities = smoothed_probabilities(counts, alpha=1.0)
    count_train_ce = mean_nll(probabilities, train_x, train_y)
    count_val_ce = mean_nll(probabilities, val_x, val_y)
    print(f"Corpus: {len(corpus):,} characters; vocabulary: {vocab_size} characters")
    print(f"Training pairs: {len(train_x):,}; validation pairs: {len(val_x):,}")
    print(f"Count model: train CE={count_train_ce:.4f}, val CE={count_val_ce:.4f}, "
          f"val perplexity={math.exp(count_val_ce):.3f}")

    model = NeuralBigram(vocab_size, seed=args.seed)
    history = []

    def record(step: int) -> None:
        train = evaluate(model, train_x, train_y)
        val = evaluate(model, val_x, val_y)
        entry = {"step": step, "train_ce": train["ce"], "val_ce": val["ce"],
                 "train_perplexity": train["perplexity"], "val_perplexity": val["perplexity"]}
        history.append(entry)
        print(f"step={step:4d} train_CE={train['ce']:.4f} val_CE={val['ce']:.4f} "
              f"val_ppl={val['perplexity']:.3f}")

    record(0)
    for step in range(1, args.steps + 1):
        selection = torch.randint(len(train_x), (args.batch_size,), generator=generator)
        train_step(model, train_x[selection], train_y[selection], learning_rate=args.lr)
        if step % args.log_every == 0 or step == args.steps:
            record(step)

    start_id = tokenizer.stoi.get("t", 0)
    token_ids = generate(
        model,
        start_id=start_id,
        num_new_tokens=240,
        temperature=args.temperature,
        seed=args.seed,
    )
    sample = tokenizer.decode(token_ids)
    print("\n--- Generated sample (character-level bigram) ---")
    print(sample)

    report = {
        "exercise": "007_bigram", "seed": args.seed, "steps": args.steps,
        "learning_rate": args.lr, "batch_size": args.batch_size,
        "vocab_size": vocab_size,
        "train_pairs": len(train_x), "val_pairs": len(val_x),
        "count_baseline": {
            "train_ce": count_train_ce,
            "val_ce": count_val_ce,
            "val_perplexity": math.exp(count_val_ce),
        },
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "history": history, "temperature": args.temperature,
        "generated_sample": sample,
    }
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)
    out = results_dir / f"bigram_seed_{args.seed}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
