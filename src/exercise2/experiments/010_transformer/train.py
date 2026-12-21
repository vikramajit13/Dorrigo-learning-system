"""Exercise 010 — TinyGPT character-level language-model experiment.

Run from repository root AFTER implementing all TODOs:
    python experiments/010_transformer/train.py --device cpu --steps 300

Requires completed Exercise 007 tokenizer and corpus, and Exercise 009's
make_lm_windows. Uses AdamW and a fixed train/validation evaluation subset.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dorrigo_learning.language.tokenizer import CharTokenizer
from dorrigo_learning.language.data import split_corpus
from dorrigo_learning.language.attention import make_lm_windows
from dorrigo_learning.language.transformer import TinyGPT, train_step, generate


@torch.no_grad()
def evaluate(model: TinyGPT, x: torch.Tensor, y: torch.Tensor, *, chunk_size: int = 128) -> dict[str, float]:
    """Compute per-token CE on the supplied FIXED evaluation subset."""
    was_training = model.training
    model.eval()
    try:
        total_loss = 0.0
        total_tokens = 0
        for i in range(0, len(x), chunk_size):
            logits = model(x[i:i + chunk_size])
            labels = y[i:i + chunk_size]
            total_loss += float(F.cross_entropy(
                logits.reshape(-1, model.vocab_size), labels.reshape(-1), reduction="sum"
            ).item())
            total_tokens += labels.numel()
        ce = total_loss / total_tokens
        return {"ce": ce, "perplexity": math.exp(ce)}
    finally:
        model.train(was_training)


def fixed_subset(x: torch.Tensor, y: torch.Tensor, maximum: int, seed: int):
    """Choose the same scattered windows every evaluation, on CPU initially."""
    if len(x) <= maximum:
        return x, y
    gen = torch.Generator(device="cpu").manual_seed(seed)
    indexes = torch.randperm(len(x), generator=gen)[:maximum]
    return x[indexes], y[indexes]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--context-length", type=int, default=16)
    p.add_argument("--d-model", type=int, default=48)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--hidden-dim", type=int, default=192)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-windows", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--new-tokens", type=int, default=160)
    p.add_argument("--corpus", type=Path, default=(
        Path(__file__).resolve().parent.parent / "007_bigram" / "data" / "corpus.txt"
    ))
    args = p.parse_args()

    if args.device == "mps" and not torch.backends.mps.is_available():
        p.error("MPS is unavailable; use --device cpu")
    for name in ("steps", "batch_size", "log_every", "eval_windows"):
        if getattr(args, name) <= 0:
            p.error(f"{name} must be positive")
    for name in ("lr", "clip_norm", "temperature"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            p.error(f"{name} must be positive and finite")
    if args.new_tokens < 0:
        p.error("new-tokens cannot be negative")
    if args.weight_decay < 0 or not math.isfinite(args.weight_decay):
        p.error("weight-decay must be nonnegative and finite")
    if args.context_length < 1:
        p.error("context-length must be positive")

    text = args.corpus.read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    train_text, val_text = split_corpus(text, train_fraction=0.9)
    train_x, train_y = make_lm_windows(tokenizer.encode(train_text), args.context_length)
    val_x, val_y = make_lm_windows(tokenizer.encode(val_text), args.context_length)
    train_eval_x, train_eval_y = fixed_subset(train_x, train_y, args.eval_windows, args.seed + 101)
    val_eval_x, val_eval_y = fixed_subset(val_x, val_y, args.eval_windows, args.seed + 102)

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    model = TinyGPT(tokenizer.vocab_size, context_length=args.context_length,
                    d_model=args.d_model, num_heads=args.heads, num_layers=args.layers,
                    hidden_dim=args.hidden_dim, seed=args.seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_eval_x, train_eval_y = train_eval_x.to(device), train_eval_y.to(device)
    val_eval_x, val_eval_y = val_eval_x.to(device), val_eval_y.to(device)
    gen = torch.Generator(device="cpu").manual_seed(args.seed + 200)

    history = []
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Corpus={len(text):,} characters, vocab={tokenizer.vocab_size}, "
          f"parameters={num_params:,}, device={device}")
    print(f"Total train windows={len(train_x):,}; val windows={len(val_x):,}; "
          f"evaluation windows={len(train_eval_x):,} train, {len(val_eval_x):,} val")

    def record(step: int) -> None:
        tr = evaluate(model, train_eval_x, train_eval_y)
        va = evaluate(model, val_eval_x, val_eval_y)
        history.append({"step": step, "train_ce": tr["ce"], "val_ce": va["ce"],
                        "train_ppl": tr["perplexity"], "val_ppl": va["perplexity"]})
        print(f"step={step:4d} train CE={tr['ce']:.4f} val CE={va['ce']:.4f} "
              f"val ppl={va['perplexity']:.3f}")

    def sync() -> None:
        if args.device == "mps":
            torch.mps.synchronize()

    sync()
    start = time.perf_counter()
    record(0)
    for step in range(1, args.steps + 1):
        indexes = torch.randint(len(train_x), (args.batch_size,), generator=gen)
        batch_x = train_x[indexes].to(device)
        batch_y = train_y[indexes].to(device)
        train_step(model, batch_x, batch_y, optimizer=optimizer, grad_clip_norm=args.clip_norm)
        if step % args.log_every == 0 or step == args.steps:
            record(step)
    sync()
    elapsed_seconds = time.perf_counter() - start

    prompt = tokenizer.encode(val_text[:min(8, args.context_length)])
    output_ids = generate(model, prompt, args.new_tokens, temperature=args.temperature, seed=args.seed)
    sample = tokenizer.decode(output_ids)
    print("\n--- Sample (character-level TinyGPT) ---\n" + sample)
    print(f"Evaluation + training elapsed: {elapsed_seconds:.2f}s")

    report = {
        "exercise": "010_transformer", "seed": args.seed, "device": args.device,
        "architecture": {"context_length": args.context_length, "d_model": args.d_model,
                         "heads": args.heads, "layers": args.layers, "hidden_dim": args.hidden_dim},
        "parameter_count": num_params, "vocab_size": tokenizer.vocab_size,
        "training": {"steps": args.steps, "batch_size": args.batch_size, "lr": args.lr,
                     "weight_decay": args.weight_decay, "clip_norm": args.clip_norm},
        "evaluation": {"sampled_fixed_windows": True, "max_windows_per_split": args.eval_windows,
                       "train_eval_windows": len(train_eval_x), "val_eval_windows": len(val_eval_x),
                       "train_total_windows": len(train_x), "val_total_windows": len(val_x)},
        "elapsed_seconds": elapsed_seconds, "history": history, "temperature": args.temperature,
        "generated_sample": sample,
    }
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"tiny_gpt_seed_{args.seed}_T{args.context_length}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Saved:", out)


if __name__ == "__main__":
    main()
