#!/usr/bin/env python
"""Build model prompts from localization tasks and pad the training batch."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import read_jsonl
from src.environment import build_prompt


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from verl.tools.tool_registry import load_all_tools

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    dest = ROOT / "data/prompts"
    dest.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "models/Qwen3-1.7B")
    tools = load_all_tools(tool_config_path=None, function_tool_path=str(ROOT / "src/tool_schemas.py"))
    schemas = [t.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for t in tools]
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    for split in ("train", "validation"):
        source = ROOT / f"data/tasks/{split}.jsonl"
        rows = read_jsonl(source)
        output, lengths = [], []
        for i, row in enumerate(rows):
            prompt = build_prompt(row, 6)
            ids = tokenizer.apply_chat_template(prompt, tools=schemas, add_generation_prompt=True,
                                                enable_thinking=False, tokenize=True)
            length = len(ids["input_ids"]) if isinstance(ids, dict) or hasattr(ids, "keys") else len(ids)
            if length > 24576:
                raise ValueError(f"{row['task_id']} prompt too long: {length}; refusing to drop it")
            lengths.append(length)
            # The environment grades file_changes by task_id. Keep labels and patches out of prompts.
            output.append({"task_id": row["task_id"], "agent_name": "localization", "prompt": prompt,
                           "data_source": "swe_smith", "ability": "code_localization",
                           "reward_model": {"style": "rule", "ground_truth": ""},
                           "extra_info": {"split": split, "index": i, "padding_duplicate": False}})
        padding = (-len(output)) % args.batch_size if split == "train" else 0
        for i in range(padding):
            output.append({**output[i], "extra_info": {"split": split, "index": len(output), "padding_duplicate": True}})
        pq.write_table(pa.Table.from_pylist(output), dest / f"{split}.parquet", compression="zstd")
        print(f"{split}: {len(rows)} tasks, {padding} padding rows, max length {max(lengths)}")


if __name__ == "__main__":
    main()
