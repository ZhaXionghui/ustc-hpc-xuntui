# scripts/prepare_math.py
"""MATH 数据预处理：JSONL → tokenized datasets（YAML 配置驱动）"""
import argparse
import json
from pathlib import Path

import yaml
from datasets import Dataset
from transformers import AutoTokenizer


def prepare_math(
    model_name: str = "Qwen/Qwen3.5-9B",
    max_length: int = 1024,
    data_dir: str = "data",
):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True, padding_side="right"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_dir = Path(data_dir) / "math_raw"

    def load_and_convert(split: str):
        rows = [
            json.loads(l) for l in (raw_dir / f"{split}.jsonl").open(encoding="utf-8")
            if l.strip()
        ]
        out = []
        for r in rows:
            answer_text = r["solution"].strip()
            final_ans = str(r["answer"]).strip()
            if "\\boxed" not in answer_text:
                answer_text = f"{answer_text}\n\\boxed{{{final_ans}}}"
            prompt_text = (
                f"<|im_start|>system\n你是一个数学助手，请给出详细推理步骤。"
                f"最终答案用 \\\\boxed{{}} 表示。<|im_end|>\n"
                f"<|im_start|>user\n{r['problem']}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            full_text = f"{prompt_text}{answer_text}<|im_end|>"
            out.append({
                "text": full_text,
                "prompt_text": prompt_text,
            })
        return out

    train_data = load_and_convert("train")

    def tokenize(example):
        result = tokenizer(
            example["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
            add_special_tokens=False,
            return_tensors=None,
        )

        prompt_ids = tokenizer(
            example["prompt_text"],
            truncation=True,
            max_length=max_length,
            padding=False,
            add_special_tokens=False,
            return_tensors=None,
        )["input_ids"]

        labels = result["input_ids"].copy()
        pad_id = tokenizer.pad_token_id

        # SFT 只训练 assistant 答案 span，system/user/prompt 前缀全部 mask 掉。
        prompt_len = min(len(prompt_ids), len(labels))
        for i in range(prompt_len):
            labels[i] = -100
        labels = [(token if token != pad_id else -100) for token in labels]

        # 极端情况下若样本被截断到没有答案 token，直接跳过 loss。
        if all(v == -100 for v in labels):
            raise ValueError("样本在 max_length 截断后不包含 assistant 答案 token，请增大 max_length。")

        result["labels"] = labels
        return result

    train_ds = Dataset.from_list(train_data).map(
        tokenize, remove_columns=["text", "prompt_text"]
    )

    out_dir = Path(data_dir)
    train_ds.save_to_disk(str(out_dir / "math_train_tokenized"))
    print(f"Done: train={len(train_ds)}, max_len={max_length}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MATH 数据预处理（YAML 配置驱动）")
    parser.add_argument("--config", type=str, required=True, help="YAML 配置文件路径")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    prepare_math(
        model_name=cfg["model_path"],
        max_length=cfg.get("max_length", 1024),
        data_dir=cfg.get("data_dir", "data"),
    )