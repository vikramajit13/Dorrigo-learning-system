# Exercise 008 — Experiment log

Record the dataset, code version and seed for each run.

| Run | C | D | H | Seed | Steps | LR | Initial val CE | Final val CE | Final val PPL | Bigram val CE |
| --- | -: | -: | -: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 4 | 16 | 64 | 11 | 1000 | 0.3 | | | | |
| Ablation A | 1 | 16 | 64 | 11 | 1000 | 0.3 | | | | |
| Ablation B | 8 | 16 | 64 | 11 | 1000 | 0.3 | | | | |

## Reflection

1. What changes when context length C goes from 1 to 4 to 8?
2. How is learned token embedding different from raw token IDs and a one-hot representation?
3. Can you verify gradient flow back to embedding_table?
4. Why does flattening preserve position, unlike simply averaging the embeddings?
5. Do validation CE and perplexity both improve? If they disagree, what's wrong?
6. Compare generated samples. Are words more plausible, or do problems remain?
7. If increasing C helps the training loss but hurts validation loss, how would you investigate?

## Experimental cautions

- Keep the train/validation boundary fixed and split the text **before** making windows.
- The count baseline in the runner uses exactly the same target examples, with only the final preceding token as context.
- Do not assume C=8 will always beat C=4; optimization, data, and capacity also matter.
- This is a small, procedurally constructed corpus for learning, not a general benchmark.
- Training metrics are recorded after parameter updates; train_step returns pre-update loss.
