"""Exercise 010 — Build a tiny decoder-only GPT-style Transformer.

Implement parts A–G. Do not use nn.MultiheadAttention, nn.Transformer,
or F.scaled_dot_product_attention in the implementation. After completing
the exercise, compare outputs against optimized APIs as an extension.

Assumes PyTorch 2.x and the language-modeling foundations from 007–009.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _positive_int(value: int, name: str, *, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def split_heads(x: Tensor, num_heads: int) -> Tensor:
    """Part A1. [B,T,D] -> [B,H,T,D/H].

    Validate x.ndim=3; positive H and divisibility D % H == 0.
    Use reshape then transpose/permute, WITHOUT a loop over heads.
    """
    # TODO (010A1)
    if x.ndim != 3:
        raise ValueError("Input tensor x must have 3 dimensions [B, T, D]")
    B, T, D = x.shape
    if num_heads <= 0:
        raise ValueError("num_heads must be a positive integer")
    if D % num_heads != 0:
        raise ValueError("The last dimension D must be divisible by num_heads")
    d_k = D // num_heads
    # Reshape to [B, T, H, d_k]
    x_reshaped = x.reshape(B, T, num_heads, d_k)
    # Transpose to [B, H, T, d_k]
    x_transposed = x_reshaped.permute(0, 2, 1, 3)
    return x_transposed
    #raise NotImplementedError("Exercise 010A1: split_heads")


def merge_heads(x: Tensor) -> Tensor:
    """[B,H,T,d] -> [B,T,H*d]."""

    if x.ndim != 4:
        raise ValueError(
            "Input tensor must have shape [B,H,T,d]"
        )

    B, H, T, d = x.shape

    # Restore token-first dimension order
    x = x.permute(0, 2, 1, 3)  # [B,T,H,d]

    # Combine the head and feature dimensions
    x = x.reshape(B, T, H * d)  # [B,T,D]

    return x

    #raise NotImplementedError("Exercise 010A2: merge_heads")


class MultiHeadCausalSelfAttention(nn.Module):
    """Part B. Manual H-head attention, input/output both [B,T,D].

    Each head gets d_k = D/H features. Four learned projections are [D,D].
    NO head-by-head Python loops: work in [B,H,T,d_k].
    """

    def __init__(self, d_model: int, num_heads: int, *, seed: int = 11) -> None:
        super().__init__()
        _positive_int(d_model, "d_model")
        _positive_int(num_heads, "num_heads")
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        gen = torch.Generator(device="cpu").manual_seed(seed)
        scale = d_model ** -0.5
        self.w_q = nn.Parameter(scale * torch.randn(d_model, d_model, generator=gen))
        self.w_k = nn.Parameter(scale * torch.randn(d_model, d_model, generator=gen))
        self.w_v = nn.Parameter(scale * torch.randn(d_model, d_model, generator=gen))
        self.w_o = nn.Parameter(scale * torch.randn(d_model, d_model, generator=gen))

    def forward(self, x: Tensor) -> Tensor:
        """Part B. Implement manual scaled dot-product causal multi-head attention.

        1. Validate x [B,T,D] (T>=1, last dimension d_model).
        2. Project Q,K,V with x @ w_q/k/v, then split_heads -> [B,H,T,d_k].
        3. scores = Q @ K.transpose(-2,-1) / sqrt(d_k) -> [B,H,T,T].
        4. Mask FUTURE key positions (j>i) with -inf BEFORE softmax.
        5. weights = softmax(scores, dim=-1); context = weights @ V.
        6. merge_heads(context) @ w_o -> [B,T,D].

        Use torch.triu(torch.ones(T,T,device=x.device,dtype=torch.bool),diagonal=1)
        as the bool mask, broadcast against [B,H,T,T].
        """
        # TODO (010B)
        if x.ndim != 3:
            raise ValueError("Input tensor x must have 3 dimensions [B, T, D]")
        B, T, D = x.shape
        if T < 1:
            raise ValueError("Sequence length T must be at least 1")
        if D != self.d_model:
            raise ValueError(f"Last dimension D must be equal to d_model ({self.d_model})")

        # 2. Project Q,K,V
        Q = x @ self.w_q
        K = x @ self.w_k
        V = x @ self.w_v

        # 3. Split heads
        Q = split_heads(Q, self.num_heads)
        K = split_heads(K, self.num_heads)
        V = split_heads(V, self.num_heads)

        # 4. Compute attention scores
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores.masked_fill_(mask, float("-inf"))

        # 5. Compute attention weights and context
        weights = F.softmax(scores, dim=-1)
        context = weights @ V

        # 6. Merge heads and project output
        output = merge_heads(context) @ self.w_o
        return output


class FeatureLayerNorm(nn.Module):
    """Part C. Normalize the LAST feature dimension independently per token.

    This is LayerNorm, NOT BatchNorm. Normalizing over sequence dimension T
    would leak future information into earlier token representations!
    """

    def __init__(self, d_model: int, *, eps: float = 1e-5) -> None:
        super().__init__()
        _positive_int(d_model, "d_model")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: Tensor) -> Tensor:
        """Part C. Normalize across D, per position: [B,T,D] -> [B,T,D].

        mu = mean(x, dim=-1, keepdim=True)
        var = mean((x-mu)**2, dim=-1, keepdim=True)  # POPULATION variance
        y = (x-mu)/sqrt(var+eps) * weight + bias
        Compare against F.layer_norm(x, (D,), weight, bias, eps).
        """
        
        
        # TODO (010C)
        mu = x.mean(dim=-1, keepdim=True)
        var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)
        y = (x - mu) / torch.sqrt(var + self.eps)
        y = y * self.weight + self.bias
       
        return y
        


class FeedForward(nn.Module):
    """Part D. Position-wise MLP: D -> hidden_dim -> D, with GELU activation."""

    def __init__(self, d_model: int, hidden_dim: int, *, seed: int = 11) -> None:
        super().__init__()
        _positive_int(d_model, "d_model")
        _positive_int(hidden_dim, "hidden_dim")
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.w1 = nn.Parameter(d_model ** -0.5 * torch.randn(d_model, hidden_dim, generator=gen))
        self.b1 = nn.Parameter(torch.zeros(hidden_dim))
        self.w2 = nn.Parameter(hidden_dim ** -0.5 * torch.randn(hidden_dim, d_model, generator=gen))
        self.b2 = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: Tensor) -> Tensor:
        """Part D. [B,T,D] -> GELU(x @ w1 + b1) @ w2 + b2 -> [B,T,D]."""
        # TODO (010D)
        Gelu = F.gelu(x @ self.w1 + self.b1)
        output = Gelu @ self.w2 + self.b2
        return output
        #raise NotImplementedError("Exercise 010D: FeedForward.forward")


class TransformerBlock(nn.Module):
    """Part E. Pre-norm decoder block with two residual additions."""

    def __init__(self, d_model: int, num_heads: int, hidden_dim: int, *, seed: int = 11) -> None:
        super().__init__()
        self.norm1 = FeatureLayerNorm(d_model)
        self.attention = MultiHeadCausalSelfAttention(d_model, num_heads, seed=seed)
        self.norm2 = FeatureLayerNorm(d_model)
        self.ffn = FeedForward(d_model, hidden_dim, seed=seed + 1)

    def forward(self, x: Tensor) -> Tensor:
        """Part E. h=x+attention(norm1(x)); return h+ffn(norm2(h))."""
        # TODO (010E)
        norm1_x = self.norm1(x)
        attention_output = self.attention(norm1_x)
        h = x + attention_output
        norm2_h = self.norm2(h)
        ffn_output = self.ffn(norm2_h)
        output = h + ffn_output
        return output
        #raise NotImplementedError("Exercise 010E: TransformerBlock.forward")


class TinyGPT(nn.Module):
    """Part F. Decoder-only GPT-style character LM: tokens [B,T] -> logits [B,T,V]."""

    def __init__(
        self, vocab_size: int, *, context_length: int = 16,
        d_model: int = 48, num_heads: int = 4,
        num_layers: int = 2, hidden_dim: int = 192,
        seed: int = 11,
    ) -> None:
        super().__init__()
        for name, value, minimum in (
            ("vocab_size", vocab_size, 2), ("context_length", context_length, 1),
            ("d_model", d_model, 1), ("num_heads", num_heads, 1),
            ("num_layers", num_layers, 1), ("hidden_dim", hidden_dim, 1),
        ):
            _positive_int(value, name, minimum=minimum)
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.token_embedding = nn.Parameter(0.2 * torch.randn(vocab_size, d_model, generator=gen))
        self.position_embedding = nn.Parameter(0.2 * torch.randn(context_length, d_model, generator=gen))
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, hidden_dim, seed=seed + 100 + layer)
            for layer in range(num_layers)
        ])
        self.final_norm = FeatureLayerNorm(d_model)
        self.output_weight = nn.Parameter(d_model ** -0.5 * torch.randn(d_model, vocab_size, generator=gen))
        self.output_bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, tokens: Tensor) -> Tensor:
        """Part F. Return next-token logits [B,T,V], NO softmax.

        Validate token IDs [B,T], torch.long, 1 <= T <= context_length,
        all IDs in [0,V). Compute embeddings + position embeddings, iterate
        over self.blocks, final_norm, then project to vocabulary logits.
        """
        # TODO (010F)
        B, T = tokens.shape
        if tokens.ndim != 2:
            raise ValueError("tokens must have 2 dimensions [B, T]")
        if tokens.dtype != torch.long:
            raise ValueError("tokens must be of dtype torch.long")
        if T < 1 or T > self.context_length:
            raise ValueError(f"Sequence length T must be in [1, {self.context_length}]")
        if (tokens < 0).any() or (tokens >= self.vocab_size).any():
            raise ValueError(f"Token IDs must be in the range [0, {self.vocab_size - 1}]")
        # Compute embeddings
        token_embeddings = self.token_embedding[tokens]
        position_embeddings = self.position_embedding[:T]
        x = token_embeddings + position_embeddings
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        logits = x @ self.output_weight + self.output_bias
        return logits

def train_step(
    model: TinyGPT, x: Tensor, y: Tensor, *,
    optimizer: torch.optim.Optimizer,
    grad_clip_norm: float = 1.0,
) -> float:
    """Part G1. One AdamW (or other optimizer) minibatch update.

    optimizer.zero_grad(set_to_none=True), logits=model(x) -> [B,T,V],
    CE(logits.reshape(-1,V), y.reshape(-1)), backward, clip gradients,
    optimizer.step(). Return PRE-update loss as float.
    """
    if not math.isfinite(grad_clip_norm) or grad_clip_norm <= 0:
        raise ValueError("grad_clip_norm must be finite and positive")
    # TODO (010G1)
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), y.reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()
    return float(loss.item())
    # raise NotImplementedError("Exercise 010G1: train_step")


@torch.no_grad()
def generate(
    model: TinyGPT,
    prompt_ids: Sequence[int],
    num_new_tokens: int,
    *,
    temperature: float = 1.0,
    seed: int = 11,
) -> list[int]:
    """Part G2. Autoregressive sampling with a fixed maximum context window.

    Preserve original prompt. Each step pass LAST <=C tokens as [1,T],
    select model(context)[0,-1,:], divide by temperature, softmax, sample
    with a seeded CPU torch.Generator (move probability vector to CPU).
    The model sees at most C tokens, but returned list grows indefinitely.
    Preserve the original model train/eval mode if you change it.
    """
    # 1. Input Validation
    if len(prompt_ids) == 0:
        raise ValueError("prompt_ids cannot be empty")
    if isinstance(num_new_tokens, bool) or not isinstance(num_new_tokens, int) or num_new_tokens < 0:
        raise ValueError("num_new_tokens must be a non-negative integer")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")

    device = model.token_embedding.device
    prompt_tensor = torch.tensor(list(prompt_ids), dtype=torch.long, device=device)

    if prompt_tensor.ndim != 1:
        raise ValueError("prompt_ids must be a 1D sequence of integers")
    if (prompt_tensor < 0).any() or (prompt_tensor >= model.vocab_size).any():
        raise ValueError(f"prompt_ids must contain integers in the range [0, {model.vocab_size - 1}]")

    # 2. Setup seeded CPU generator & preserve model mode
    generator = torch.Generator(device="cpu").manual_seed(seed)

    was_training = model.training
    model.eval()

    # Keep a running Python list for the output, and a rolling [1, <=C] tensor for the model
    generated_tokens = [int(t) for t in prompt_ids]
    context = prompt_tensor[-model.context_length :].unsqueeze(0)  # Shape: [1, min(len(prompt), C)]

    try:
        for _ in range(num_new_tokens):
            # Forward pass on at most C tokens: [1, T] -> [1, T, V] -> [V]
            logits = model(context)[0, -1, :] / temperature
            probs = torch.softmax(logits, dim=-1).cpu()

            # Sample next token ID using the seeded CPU generator
            next_token_id = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
            generated_tokens.append(next_token_id)

            # Append new token and slice to keep at most model.context_length tokens
            next_token_tensor = torch.tensor([[next_token_id]], dtype=torch.long, device=device)
            context = torch.cat([context, next_token_tensor], dim=1)[:, -model.context_length :]
    finally:
        if was_training:
            model.train()

    return generated_tokens
