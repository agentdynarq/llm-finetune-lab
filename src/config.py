"""Training configuration. Defaults are set for a small model so the pipeline
can be run end to end, and every field can be overridden from the CLI."""
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Config:
    # Base model to fine-tune. TinyLlama runs on a free Colab GPU.
    # For a quick CPU smoke test, use: --base-model distilgpt2
    base_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    train_file: str = "data/train.jsonl"
    eval_file: str = "data/eval.jsonl"
    output_dir: str = "outputs/adapter"

    max_seq_len: int = 512
    epochs: float = 3.0
    batch_size: int = 2
    learning_rate: float = 2e-4
    logging_steps: int = 5

    # LoRA hyper-parameters
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: Optional[List[str]] = None  # auto-picked if left as None


def default_target_modules(model_name: str) -> List[str]:
    """Which attention projections LoRA adapts, based on the model family."""
    name = model_name.lower()
    if "gpt2" in name:
        return ["c_attn"]
    # llama / tinyllama / mistral / qwen and most modern decoders
    return ["q_proj", "v_proj"]
