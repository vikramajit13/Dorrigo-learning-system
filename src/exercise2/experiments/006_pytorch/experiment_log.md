# Exercise 006 — Experiment log

## Hypothesis

Tensor operations should reproduce the scalar classifier's mathematical behavior while supporting batched inputs more efficiently. PyTorch autograd should match our analytical and scalar-engine gradients within expected floating-point tolerance.

## Environment

- Mac chip / macOS:
- Python version:
- PyTorch version:
- Device tested (CPU / MPS):
- Seed:
- Model architecture: 2 -> 8 (ReLU) -> 3
- Train / validation data sizes: 90 / 45

## Correctness results

- Affine output matched reference:
- Cross-entropy matched PyTorch reference:
- Gradients matched reference:
- Extreme-logit behavior:

## Training results

| Step | Train CE | Validation CE | Train accuracy | Validation accuracy |
|---:|---:|---:|---:|---:|
| 0 | | | | |
| 100 | | | | |
| 400 | | | | |

## CPU versus MPS

- CPU wall time:
- MPS wall time:
- Did synchronizing device execution matter?
- Why might MPS be slower for this small network?

## Explain in your own words

1. Why does `[B,2] @ [2,8]` result in `[B,8]`?
2. Why is `[8]` bias broadcasting valid?
3. What does `grad_fn` represent, compared with your scalar `Value._backward`?
4. Why do you clear grads **before** backprop rather than resetting all grads inside `backward()` as your scalar engine did?
5. Why must the parameter update be performed under `torch.no_grad()`?
6. What is the difference between a pre-update training loss and a post-update evaluation loss?

## Failures and next experiments

-
