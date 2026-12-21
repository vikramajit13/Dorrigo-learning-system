"""Experiment 008 — neural fixed-context LM vs count-based bigram baseline.

Example:
  python experiments/008_context_mlp/train.py --steps 1000 --context-length 4 --seed 11
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from dorrigo_learning.language.tokenizer import CharTokenizer
from dorrigo_learning.language.data import split_corpus
from dorrigo_learning.language.bigram import count_bigrams, smoothed_probabilities, mean_nll
from dorrigo_learning.language.context import ContextMLP, make_context_windows, train_step, generate


@torch.no_grad()
def evaluate(model: ContextMLP, x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    ce = float(F.cross_entropy(model(x), y).item())
    return {"ce": ce, "perplexity": math.exp(ce)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--context-length", type=int, default=4)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.3)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument(
        "--corpus", type=Path,
        default=Path(__file__).resolve().parent.parent / "007_bigram" / "data" / "corpus.txt",
        help="Uses the original corpus from Exercise 007 unless overridden",
    )
    args = parser.parse_args()
    if args.steps <= 0 or args.batch_size <= 0 or args.log_every <= 0:
        parser.error("steps, batch-size, and log-every must be positive")
    if args.context_length < 1 or args.embedding_dim < 1 or args.hidden_dim < 1:
        parser.error("context-length, embedding-dim, and hidden-dim must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be finite and positive")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("temperature must be finite and positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is not available; use --device cpu")

    corpus = args.corpus.read_text(encoding="utf-8")
    tokenizer = CharTokenizer(corpus)
    train_text, val_text = split_corpus(corpus, train_fraction=0.9)
    train_x, train_y = make_context_windows(tokenizer.encode(train_text), args.context_length)
    val_x, val_y = make_context_windows(tokenizer.encode(val_text), args.context_length)

    # A fair count bigram baseline uses exactly the SAME next-token labels,
    # conditioning only on the last token of each context window.
    counts = count_bigrams(train_x[:, -1], train_y, tokenizer.vocab_size)
    bigram_p = smoothed_probabilities(counts, alpha=1.0)
    bigram_val_ce = mean_nll(bigram_p, val_x[:, -1], val_y)

    device = torch.device(args.device)
    model = ContextMLP(
        tokenizer.vocab_size,
        context_length=args.context_length,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        seed=args.seed,
    ).to(device)
    train_x, train_y = train_x.to(device), train_y.to(device)
    val_x, val_y = val_x.to(device), val_y.to(device)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    history: list[dict[str, float | int]] = []

    print(f"Corpus={len(corpus):,} characters, vocabulary={tokenizer.vocab_size}")
    print(f"Train examples={len(train_x):,}, validation examples={len(val_x):,}")
    print(f"Context={args.context_length}, embedding dim={args.embedding_dim}, hidden dim={args.hidden_dim}")
    print(f"Count bigram baseline: validation CE={bigram_val_ce:.4f}, PPL={math.exp(bigram_val_ce):.3f}")
    print(f"Model parameters={sum(p.numel() for p in model.parameters()):,}")

    def record(step: int) -> None:
        tr = evaluate(model, train_x, train_y)
        va = evaluate(model, val_x, val_y)
        history.append({
            "step": step, "train_ce": tr["ce"], "val_ce": va["ce"],
            "train_ppl": tr["perplexity"], "val_ppl": va["perplexity"],
        })
        print(f"step={step:4d} train CE={tr['ce']:.4f} val CE={va['ce']:.4f} val PPL={va['perplexity']:.3f}")

    record(0)
    for step in range(1, args.steps + 1):
        indices = torch.randint(len(train_x), (args.batch_size,), generator=gen).to(device)
        train_step(model, train_x[indices], train_y[indices], learning_rate=args.lr)
        if step % args.log_every == 0 or step == args.steps:
            record(step)

    prompt_text = train_text[:args.context_length]
    prompt_ids = tokenizer.encode(prompt_text)
    sample_ids = generate(model, prompt_ids, 240, temperature=args.temperature, seed=args.seed)
    sample = tokenizer.decode(sample_ids)
    print("\n--- Generated sample ---\n" + sample)

    report = {
        "exercise": "008_context_mlp", "seed": args.seed,
        "context_length": args.context_length, "embedding_dim": args.embedding_dim,
        "hidden_dim": args.hidden_dim, "steps": args.steps,
        "learning_rate": args.lr, "batch_size": args.batch_size,
        "vocab_size": tokenizer.vocab_size,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_examples": len(train_x), "val_examples": len(val_x),
        "count_bigram_baseline": {"val_ce": bigram_val_ce, "val_ppl": math.exp(bigram_val_ce)},
        "history": history, "temperature": args.temperature, "generated_sample": sample,
    }
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"context_mlp_C{args.context_length}_seed_{args.seed}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
