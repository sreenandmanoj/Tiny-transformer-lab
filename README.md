# Tiny Transformer Lab

A minimal character-level decoder-only Transformer in PyTorch. Train a tiny language model on the included public-domain-style sample text, inspect the loss curve, and generate text.

## Run

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py --steps 1500
python generate.py --prompt "ROMEO:" --tokens 300
```

A CPU run is supported but may be slow. Use `--steps 200` for a quick smoke test. The sample text is only a tiny demonstration corpus; do not interpret its output as general language ability.

## Concepts

- Character tokenizer
- Token and positional embeddings
- Causal self-attention
- Transformer blocks
- Cross-entropy training objective
- Autoregressive sampling

## Suggested experiments

Change `n_layer`, `n_head`, `n_embd`, context length, learning rate, and random seed. Record validation loss and generation samples. Compare runs only when the data split and settings are controlled.
