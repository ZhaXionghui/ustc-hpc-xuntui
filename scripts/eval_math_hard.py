# scripts/eval_math_hard.py
"""
MATH Hard 评测脚本（YAML 配置驱动，与训练脚本一致）
默认口径：`hendrycks/math` 的 test 子集 `level == 5`
"""
import argparse
import json
import re
import time
from pathlib import Path

import yaml
import torch
import torch_npu
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

import os
import torch.distributed as dist

STOP_MARKERS = [
    "<|im_end|>",
    "<|im_start|>user",
    "\nuser\n",
]


def build_prompt(problem: str) -> str:
    return (
        f"<|im_start|>system\n你是一个数学助手，请给出详细推理步骤。"
        f"最终答案用 \\\\boxed{{}} 表示。<|im_end|>\n"
        f"<|im_start|>user\n{problem}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

def trim_assistant_response(text: str) -> str:
    cut_points = [text.find(marker) for marker in STOP_MARKERS if marker in text]
    if cut_points:
        text = text[:min(cut_points)]
    return text.strip()


def normalize_answer(text: str) -> str:
    text = text.strip()
    text = text.replace("\\,", "")
    text = text.replace(" ", "")
    text = text.strip("$")
    text = text.replace("\\left", "").replace("\\right", "")
    return text

def extract_boxed_answer(text: str):
    # 1. 优先寻找最后出现的 \boxed{
    head = "\\boxed{"
    idx = text.rfind(head)
    if idx != -1:
        start = idx + len(head)
        brace_count = 1
        for i in range(start, len(text)):
            if text[i] == '{':
                brace_count += 1
            elif text[i] == '}':
                brace_count -= 1
            
            # 当右括号与最初的左括号闭合时，提取内容
            if brace_count == 0:
                raw = text[start:i]
                return normalize_answer(raw), "boxed", text[idx:i+1]

    # 2. 回退寻找最后出现的 boxed{ (不带斜杠)
    head2 = "boxed{"
    idx2 = text.rfind(head2)
    if idx2 != -1:
        start = idx2 + len(head2)
        brace_count = 1
        for i in range(start, len(text)):
            if text[i] == '{':
                brace_count += 1
            elif text[i] == '}':
                brace_count -= 1
            
            if brace_count == 0:
                raw = text[start:i]
                return normalize_answer(raw), "boxed_no_slash", text[idx2:i+1]

    # 3. 再回退寻找最后的数字
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
    if numbers:
        raw = numbers[-1]
        return normalize_answer(raw), "last_number_fallback", raw
        
    return "", "not_found", ""


def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件"""
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_math_hard(
    model_path: str,
    adapter_path: str = None,
    test_path: str = "data/math_hard/test_level5.jsonl",
    max_new_tokens: int = 512,
    npu_device: int = 0,
    max_samples: int = None,
    batch_size: int = 16,
):
    # 1. 显式初始化 NPU 分布式环境 (hccl 后端)
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    # 2. 绑定当前进程到对应的 NPU (至关重要)
    device = f"npu:{local_rank}"
    torch_npu.npu.set_device(device)
    # 2. 模型加载，精准分配到当前进程对应的 NPU 卡
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    # Decoder-only 模型批量生成时必须使用左填充，否则最后一个有效 token 位置会错位。
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16,
        device_map=device, trust_remote_code=True
    )
    if adapter_path:
        model = PeftModel.from_pretrained(base_model, adapter_path)
    else:
        model = base_model
    model.eval()

    # 3. 读取并切分测试集 (数据并行的核心)
    test_rows = []
    with Path(test_path).open(encoding="utf-8") as f:
        for idx, l in enumerate(f):
            if l.strip():
                row = json.loads(l)
                row["global_id"] = idx + 1  # 注入最原始的全局题号
                test_rows.append(row)
    if max_samples:
        test_rows = test_rows[:max_samples]
    # 交错切片：例如 8 卡时，卡 0 处理索引 0, 8, 16；卡 1 处理 1, 9, 17...
    local_test_rows = test_rows[rank::world_size]
    local_correct = 0
    local_total = len(local_test_rows)
    local_results = []
    start_time = time.time()
    if rank == 0:
        print(f"[Rank 0] Data successfully split. Total: {len(test_rows)}, Local size per NPU: ~{local_total}")
    # 4. 局部批量推理
    # 批量推理：利用左填充和 batch decode 提升评测吞吐。
    for i in range(0, local_total, batch_size):
        batch_samples = local_test_rows[i : i + batch_size]
        batch_prompts = []
        batch_ground_truths = []

        for sample in batch_samples:
            problem = sample["problem"]
            ground_truth = normalize_answer(sample["answer"])
            batch_prompts.append(build_prompt(problem))
            batch_ground_truths.append(ground_truth)

        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        # 左填充批量生成时，生成内容统一追加在 padded input 之后，按公共 input_len 切片即可。
        input_len = inputs.input_ids.shape[1]
        generated_tokens = outputs[:, input_len:]
        responses = tokenizer.batch_decode(
            generated_tokens, skip_special_tokens=False
        )

        for j, response in enumerate(responses):
            trimmed_response = trim_assistant_response(response)
            predicted, extraction_method, raw_prediction_span = extract_boxed_answer(
                trimmed_response
            )
            ground_truth = batch_ground_truths[j]
            is_correct = predicted == ground_truth

            if is_correct:
                local_correct += 1

            local_results.append({
                "id": batch_samples[j]["global_id"], # 直接读取真实的全局题号，摒弃 i+j
                "type": batch_samples[j].get("type"),
                "level": batch_samples[j].get("level"),
                "problem": batch_samples[j]["problem"],
                "ground_truth": ground_truth,
                "prediction": predicted,
                "full_response": response,
                "trimmed_response": trimmed_response,
                "extraction_method": extraction_method,
                "raw_prediction_span": raw_prediction_span,
                "correct": is_correct,
            })

        current_processed = min(i + batch_size, local_total)
        # 为了避免刷屏，只在 Rank 0 打印进度
        if rank == 0 and (current_processed >= local_total or (i // batch_size) % 5 == 0):
            elapsed = time.time() - start_time
            print(
                f"[Rank 0 Progress] [{current_processed}/{local_total}] "
                f"Local Acc: {local_correct/current_processed*100:.2f}% | "
                f"Local Speed: {current_processed/elapsed:.2f} samples/s"
            )

    return local_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MATH Hard 评测（YAML 配置驱动）")
    parser.add_argument("--config", type=str, required=True, help="YAML 评测配置文件路径")
    args = parser.parse_args()

    cfg = load_config(args.config)
    suffix = cfg.get("suffix", "")
    tag = "lora" if cfg.get("adapter_path") else "base"
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    # 【修复重点】：在加载任何模型之前，先抢占显存初始化 HCCL 通信组
    if world_size > 1:
        if not dist.is_initialized():
            torch_npu.npu.set_device(f"npu:{local_rank}") # 提前绑定设备
            dist.init_process_group(backend="hccl")
            # 【核心修复 1】执行一次 Dummy 通信，强制 HCCL 立即分配底层的通信 Buffer
            dummy_tensor = torch.zeros(1).to(f"npu:{local_rank}")
            dist.all_reduce(dummy_tensor)

    # 执行评估，获取当前卡的局部结果
    local_results = evaluate_math_hard(
        model_path=cfg["model_path"],
        adapter_path=cfg.get("adapter_path", None),
        test_path=cfg.get("test_path", "data/math_hard/test_level5.jsonl"),
        max_new_tokens=cfg.get("max_new_tokens", 4096),
        max_samples=cfg.get("max_samples", None),
        batch_size=cfg.get("batch_size", 16),
    )
    out_dir = Path(cfg.get("output_dir", "eval_results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    # 6. 将当前卡的结果暂存为本地临时文件，规避 NPU 张量跨进程 gather 容易卡死的问题
    tmp_file = out_dir / f".tmp_results_rank_{rank}.json"
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(local_results, f, ensure_ascii=False)

    # 【核心修复 2】推理结束，手动触发垃圾回收，并强制 NPU 清空保留的 KV Cache 显存碎片
    import gc
    gc.collect()
    torch_npu.npu.empty_cache()
    # 7. 设置屏障，等待所有卡完成推理写入（此时由于已经在开头初始化过，这里直接调用即可）
    if world_size > 1:
        dist.barrier(device_ids=[local_rank])

    # 8. 由 Rank 0 统一读取所有临时文件，合并、排序、计算全局准确率并输出最终文件
    if rank == 0:
        all_results = []
        for r in range(world_size):
            p = out_dir / f".tmp_results_rank_{r}.json"
            if p.exists():
                with open(p, "r", encoding="utf-8") as f:
                    all_results.extend(json.load(f))
                p.unlink()  # 读取完毕后删除临时文件

        # 按照最初注入的 global_idx (即 id) 恢复原始数据集的顺序
        all_results.sort(key=lambda x: x["id"])

        total_count = len(all_results)
        correct_count = sum(1 for item in all_results if item["correct"])
        global_accuracy = (correct_count / total_count * 100) if total_count > 0 else 0.0

        combined_output = {
            "summary": {
                "config_file": args.config,
                "model": cfg["model_path"],
                "adapter": cfg.get("adapter_path"),
                "accuracy": global_accuracy,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "correct": correct_count,
                "total": total_count,
            },
            "details": all_results
        }
        
        out_path = out_dir / f"math_hard_eval_{tag}_{suffix}.json"
        out_path.write_text(json.dumps(combined_output, indent=2, ensure_ascii=False))
        
        print(f"\n{'='*50}")
        print(f"Distributed MATH Hard Evaluation Finished")
        print(f"{'='*50}")
        print(f"  Total Samples: {total_count}")
        print(f"  Total Correct: {correct_count}")
        print(f"  Global Accuracy: {global_accuracy:.2f}%")
        print(f"  Saved to: {out_path}")
        print(f"{'='*50}")