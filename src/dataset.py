"""Load the instruction data and turn it into training tensors.

Only the response tokens contribute to the loss. The prompt tokens are masked
with -100 so the model learns to *produce* answers, not to copy the prompt.
`torch` is imported lazily so the pure helpers here stay importable without it.
"""
import json
from typing import List, Dict
from .prompt import build_prompt


def load_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class CausalSFTDataset:
    """Builds input_ids and prompt-masked labels for each example."""

    def __init__(self, examples: List[Dict], tokenizer, max_len: int = 512):
        eos = tokenizer.eos_token or ""
        self.rows = []
        for ex in examples:
            prompt = build_prompt(ex["instruction"], ex.get("input", ""))
            full = prompt + ex["output"].strip() + eos

            input_ids = tokenizer(full, truncation=True, max_length=max_len)["input_ids"]
            prompt_len = len(tokenizer(prompt, truncation=True, max_length=max_len)["input_ids"])
            prompt_len = min(prompt_len, len(input_ids))

            labels = [-100] * prompt_len + input_ids[prompt_len:]
            self.rows.append({"input_ids": input_ids, "labels": labels})

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Dict:
        return self.rows[i]
