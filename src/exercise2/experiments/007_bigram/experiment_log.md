# Exercise 007 — Experiment log

- Git commit / code version:
- Corpus: bundled original synthetic corpus (`data/corpus.txt`)
- Vocabulary size:
- Train / validation characters:
- Model size (parameters):
- Training steps / batch size / LR / seed:

| Model | Train CE | Val CE | Val perplexity |
|---|---:|---:|---:|
| Count bigram + Laplace smoothing | | | |
| Neural bigram, initial | | | |
| Neural bigram, final | | | |

## Generated samples

- Seed and temperature:
- 200-character sample:

## Analysis

1. Does val CE track train CE?
2. Why is the count model a meaningful baseline?
3. Why do local sequences look more plausible than full sentences?
4. Can this model ever use context older than one character?
5. What would you change if validation CE worsens while train CE improves?
