# Exercise 010 — Experiment log

## Hypothesis

Why should multi-head attention + FFN + pre-layer normalization improve over a single-head attention model? Write a falsifiable hypothesis before running.

## Config and reproducibility

- Date, commit/hash, OS/PyTorch version:
- Device and dtype:
- Data source and train/validation split:
- Context length:
- d_model, heads, layers, FFN hidden dimension:
- Seed:
- LR, optimizer, weight decay, gradient clip norm:
- Steps, batch size, evaluation-window sampling:

## Acceptance checks

- [ ] 010A head split/merge exact round trip
- [ ] 010B masked attention cannot see future tokens
- [ ] 010C manual LayerNorm matches reference
- [ ] 010D position-wise FFN
- [ ] 010E two pre-norm residual connections
- [ ] 010F logits [B,T,V], gradients through all parameters, no leakage
- [ ] 010G AdamW training and deterministic seeded sampling

## Results

| Model | Params | Train CE | Val CE | Val PPL | Notes |
|---|---:|---:|---:|---:|---|
| Ex 009 single-head | | | | | |
| Ex 010 one head (ablation) | | | | | |
| Ex 010 four heads | | | | | |
| Ex 010 four heads, one block | | | | | |

**Important caveat:** Exercise 009 and 010 use different architectures and optimizers, so an unrestricted comparison does *not* isolate the effect of multiple heads. Run ablations WITHIN Exercise 010 at a constant d_model and dataset to make head-count comparisons more meaningful. Even then, head dimension and optimization change.

## Numerical/system notes

- On small models, CPU may outperform MPS due to launch overhead.
- If benchmarking MPS, synchronize before/after timing.
- Train and validation CE are computed on fixed sampled windows by default for speed; report that fact.
- Overlapping windows are correlated; token count is not the number of independent examples.

## Explain in your own words

1. Why is the shape [B,H,T,T] for attention weights?
2. Why is `d_model % num_heads == 0` required in our implementation?
3. Why must `LayerNorm` normalize over D, not across T?
4. How do pre-norm residual pathways help gradient propagation?
5. Why is softmax applied to attention scores but NOT to LM output logits before `F.cross_entropy`?
6. Explain why a low training loss is insufficient evidence of generalization.
7. Which part(s) scale quadratically with context length T?

## Next experiment

Change one variable at a time; use held-out CE and inspect samples.
