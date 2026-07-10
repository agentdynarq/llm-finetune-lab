"""Load the base model plus the trained LoRA adapter and generate a response."""
from .config import Config
from .prompt import build_prompt


def generate(cfg: Config, instruction: str, input_text: str = "", max_new_tokens: int = 200) -> str:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(cfg.output_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(cfg.base_model)
    model = PeftModel.from_pretrained(base, cfg.output_dir)
    model.eval()

    prompt = build_prompt(instruction, input_text)
    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()
