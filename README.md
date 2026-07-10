# llm-finetune-lab

[![tests](https://github.com/agentdynarq/llm-finetune-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/agentdynarq/llm-finetune-lab/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A small, readable lab for **instruction fine-tuning a language model with LoRA**. It takes a base model, trains lightweight LoRA adapters on a set of instruction/response examples, saves the adapter, and lets you generate with it. The whole thing is plain `transformers` + `peft`, so every step is visible instead of hidden behind a wrapper.

Defaults are set for **TinyLlama-1.1B**, which trains on a free Colab GPU in a few minutes. For a quick check on a laptop with no GPU, you can point it at `distilgpt2`.

## What LoRA does

Full fine-tuning updates every weight in the model, which is slow and produces a huge copy of the model. **LoRA** (Low-Rank Adaptation) freezes the original weights and trains only small low-rank matrices that sit next to the attention layers. You end up training well under 1% of the parameters, and the saved adapter is a few megabytes instead of gigabytes. At inference the adapter is loaded on top of the frozen base model.

## The pipeline

```
instruction data (jsonl)
      │  format with the prompt template  (src/prompt.py)
      ▼
prompt + response text
      │  tokenize, mask the prompt tokens  (src/dataset.py)
      ▼
input_ids + labels (loss only on the response)
      │  LoRA adapters via peft, Trainer   (src/train.py)
      ▼
saved adapter  ──►  generate answers       (src/generate.py)
```

The key detail: during training the **prompt tokens are masked out of the loss** (set to `-100`). The model is only scored on the response, so it learns to *answer*, not to echo the instruction.

## Quickstart

```bash
pip install -r requirements.txt

# Fine-tune (TinyLlama by default; use a GPU / Colab for a real run)
python cli.py train

# Quick CPU smoke test to prove the pipeline runs end to end
python cli.py train --base-model distilgpt2 --epochs 1

# Generate with the trained adapter
python cli.py generate "Explain what RAG is in one sentence."
python cli.py generate "Summarise this." --input "TinyLlama is a small 1.1B parameter language model."
```

The instruction data lives in `data/train.jsonl` and `data/eval.jsonl`. Each line is one example:

```json
{"instruction": "Explain LoRA in one sentence.", "input": "", "output": "LoRA trains small low-rank adapters while the base weights stay frozen."}
```

## Configuration

Edit `src/config.py` or pass flags. Common settings:

| Field | Default | Meaning |
|---|---|---|
| `base_model` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | model to adapt |
| `epochs` | `3` | passes over the data |
| `lora_r` | `8` | rank of the LoRA matrices |
| `lora_alpha` | `16` | LoRA scaling |
| `target_modules` | auto | which layers LoRA adapts (`q_proj,v_proj` for LLaMA, `c_attn` for GPT-2) |
| `max_seq_len` | `512` | token cutoff per example |

## Project structure

```
llm-finetune-lab/
  cli.py              train / generate commands
  src/
    config.py         hyper-parameters and defaults
    prompt.py         the instruction prompt template
    dataset.py        load jsonl + build prompt-masked training tensors
    train.py          LoRA setup, Trainer, save the adapter
    generate.py       load base + adapter and generate
  data/
    train.jsonl       instruction/response examples
    eval.jsonl        held-out examples
  tests/              pure-python tests for the prompt + data
  requirements.txt
```

## Tests

The prompt template and data loading are covered by tests that need no model download:

```bash
python -m unittest discover -s tests -v
```

## Notes and limitations

- This is a teaching-sized dataset. With a dozen examples the model learns the *format and style*, not new deep knowledge. Swap in a larger dataset for real gains.
- Training on CPU works for `distilgpt2` but is slow for TinyLlama. Use a GPU or Colab for the default model.
- 4-bit quantised training (QLoRA) is a natural next step for larger base models.

## Roadmap

- QLoRA (4-bit) for bigger base models on small GPUs.
- Evaluation: compare base vs fine-tuned on the held-out `eval.jsonl`.
- Merge the adapter into the base weights for single-file deployment.

## License

MIT
