# scripts/train_lora.py
"""
原生 PyTorch LoRA 微调脚本
- 所有参数通过 YAML 配置文件管理，运行时只需 --config <file>
- 手写训练循环，每 step 采集 NPU 状态
- SwanLab 实时可视化：Loss / LR / MFU / HBM / AI-Core / 吞吐量
- 支持 DeepSpeed ZeRO-2/3
- 支持 Qwen3.5 / Qwen3.6 全系列
"""
import argparse
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import yaml
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType

# NPU 监控
from npu_monitor import NPUMonitor


def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件"""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


class TrainConfig:
    """将 YAML dict 转为带默认值的配置对象"""

    def __init__(self, cfg: dict):
        # 模型
        self.model_path = cfg["model_path"]
        self.is_moe = cfg.get("is_moe", False)
        self.active_params = cfg.get("active_params", None)

        # LoRA
        self.lora_rank = int(cfg.get("lora_rank", 8))
        self.lora_alpha = int(cfg.get("lora_alpha", 16))
        self.lora_dropout = float(cfg.get("lora_dropout", 0.05))
        self.lora_target = cfg.get("lora_target", "q_proj,k_proj,v_proj,o_proj")

        # 数据
        self.data_dir = cfg.get("data_dir", "data")
        self.max_length = int(cfg.get("max_length", 1024))

        # 训练超参
        self.epochs = int(cfg.get("epochs", 3))
        self.batch_size = int(cfg.get("batch_size", 32))
        self.grad_accum = int(cfg.get("grad_accum", 1))
        self.lr = float(cfg.get("lr", 2e-4))
        self.warmup_ratio = float(cfg.get("warmup_ratio", 0.03))
        self.weight_decay = float(cfg.get("weight_decay", 0.01))
        self.gradient_checkpointing = cfg.get("gradient_checkpointing", True)

        # 输出
        self.output_dir = cfg.get("output_dir", "/tmp/zxh/output")
        self.log_dir = cfg.get("log_dir", "logs")
        self.profiling_dir = cfg.get("profiling_dir", "profiling")
        self.save_steps = int(cfg.get("save_steps", 500))
        self.log_steps = int(cfg.get("log_steps", 10))

        # DeepSpeed
        self.deepspeed = cfg.get("deepspeed", None)

        # 多机配置（可选，仅在非 torchrun 场景下手动使用）
        self.hostfile = cfg.get("hostfile", None)
        self.master_addr = cfg.get("master_addr", None)
        self.master_port = int(cfg.get("master_port", 29500))

        # SwanLab 实验追踪
        swanlab_cfg = cfg.get("swanlab", None)
        if swanlab_cfg:
            self.swanlab_enabled = swanlab_cfg.get("mode", "cloud") != "disabled"
            self.swanlab_project = swanlab_cfg.get("project", "lora-finetune-910c")
            self.swanlab_experiment_name = swanlab_cfg.get("experiment_name", None)
            self.swanlab_mode = swanlab_cfg.get("mode", "cloud")
            self.swanlab_description = swanlab_cfg.get("description", None)
        else:
            self.swanlab_enabled = False
            self.swanlab_project = "lora-finetune-910c"
            self.swanlab_experiment_name = None
            self.swanlab_mode = "disabled"
            self.swanlab_description = None

    def __repr__(self):
        return (
            f"TrainConfig(\n"
            f"  model={self.model_path},\n"
            f"  lora=r{self.lora_rank}/a{self.lora_alpha},\n"
            f"  batch={self.batch_size}×{self.grad_accum},\n"
            f"  lr={self.lr}, epochs={self.epochs},\n"
            f"  deepspeed={'YES' if self.deepspeed else 'NO'},\n"
            f"  moe={self.is_moe}\n"
            f")"
        )


def setup_distributed(cli_local_rank: int = -1):
    """初始化分布式训练，兼容 torchrun 和 deepspeed launcher"""
    if "RANK" in os.environ:
        dist.init_process_group("hccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", cli_local_rank if cli_local_rank >= 0 else 0))
        torch.npu.set_device(local_rank)
        return rank, world_size, local_rank
    if cli_local_rank >= 0:
        torch.npu.set_device(cli_local_rank)
        return 0, 1, cli_local_rank
    return 0, 1, 0


def load_deepspeed_config(config_path: str) -> dict:
    """读取 DeepSpeed JSON 配置文件。"""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_deepspeed_auto_fields(ds_cfg: dict, train_cfg: TrainConfig, world_size: int) -> dict:
    """将当前环境不兼容的 DeepSpeed 'auto' 批大小字段物化为显式数值。"""
    resolved = json.loads(json.dumps(ds_cfg))

    if resolved.get("gradient_accumulation_steps") == "auto":
        resolved["gradient_accumulation_steps"] = int(train_cfg.grad_accum)
    elif "gradient_accumulation_steps" in resolved:
        resolved["gradient_accumulation_steps"] = int(resolved["gradient_accumulation_steps"])

    if resolved.get("train_micro_batch_size_per_gpu") == "auto":
        resolved["train_micro_batch_size_per_gpu"] = int(train_cfg.batch_size)
    elif "train_micro_batch_size_per_gpu" in resolved:
        resolved["train_micro_batch_size_per_gpu"] = int(resolved["train_micro_batch_size_per_gpu"])

    if resolved.get("train_batch_size") == "auto":
        resolved["train_batch_size"] = int(train_cfg.batch_size) * int(train_cfg.grad_accum) * int(world_size)
    elif "train_batch_size" in resolved:
        resolved["train_batch_size"] = int(resolved["train_batch_size"])

    if resolved.get("gradient_clipping") == "auto":
        resolved["gradient_clipping"] = 1.0

    return resolved


def main():
    # ---- 解析参数：兼容 DeepSpeed 注入的 --local_rank ----
    parser = argparse.ArgumentParser(description="LoRA 微调训练（YAML 配置驱动）")
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="DeepSpeed launcher 注入的本地 rank（torchrun 场景通常走环境变量）",
    )
    parser.add_argument("--config", type=str, required=True, help="YAML 配置文件路径")
    args = parser.parse_args()

    # ---- 加载 YAML 配置 ----
    cfg = load_config(args.config)
    config = TrainConfig(cfg)

    rank, world_size, local_rank = setup_distributed(args.local_rank)

    if rank == 0:
        print(f"{'='*60}")
        print(f"LoRA Fine-tuning on Ascend 910C")
        print(f"  Config file: {args.config}")
        print(f"  {config}")
        print(f"  World: {world_size} GPUs")
        print(f"{'='*60}")

        # 保存配置副本到输出目录（可复现）
        config_out_dir = Path(config.output_dir)
        config_out_dir.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy2(args.config, config_out_dir / "train_config.yaml")
        print(f"  Config saved to {config_out_dir / 'train_config.yaml'}")

    # ---- 1. 加载 Tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_path, trust_remote_code=True, padding_side="right"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- 2. 加载模型 ----
    model_kwargs = {
        "dtype": torch.bfloat16,
        "trust_remote_code": True,
        # 【核心修复】强制使用原生 Eager 注意力机制，
        # 避开底层 SDPA 算子在 Gradient Checkpointing 重算时的维度坍缩 Bug
        # "attn_implementation": "eager",
    }

    if config.deepspeed:
        model = AutoModelForCausalLM.from_pretrained(config.model_path, **model_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            config.model_path, device_map={"": local_rank}, **model_kwargs
        )

    # ---- 3. 配置 LoRA ----
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.lora_target.split(","),
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Gradient Checkpointing：用计算换显存，避免存储激活值
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    if rank == 0:
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Total params: {total/1e9:.2f}B, Trainable: {trainable/1e6:.2f}M ({trainable/total*100:.4f}%)")

    # ---- 4. DeepSpeed 初始化 ----
    if config.deepspeed:
        import deepspeed

        # ZeRO-2/3 不能依赖 DummyOptim；LoRA 场景只把可训练参数交给优化器。
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params, lr=config.lr, weight_decay=config.weight_decay
        )

        raw_ds_config = load_deepspeed_config(config.deepspeed)
        resolved_ds_config = resolve_deepspeed_auto_fields(
            raw_ds_config, config, world_size
        )

        if rank == 0:
            print("  DeepSpeed resolved batch config:")
            print(f"    train_micro_batch_size_per_gpu = {resolved_ds_config['train_micro_batch_size_per_gpu']}")
            print(f"    gradient_accumulation_steps = {resolved_ds_config['gradient_accumulation_steps']}")
            print(f"    train_batch_size = {resolved_ds_config['train_batch_size']}")
            print(f"    world_size = {world_size}")
            print(f"    optimizer = AdamW(trainable_params={len(trainable_params)})")

        model_engine, optimizer, _, lr_scheduler = deepspeed.initialize(
            model=model,
            model_parameters=trainable_params,
            optimizer=optimizer,
            config=resolved_ds_config,
        )
    else:
        # 仅多卡时使用 DDP；单卡直接收归 model
        if world_size > 1:
            model = DDP(model, device_ids=[local_rank])
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )

    # ---- 5. 加载数据 ----
    from datasets import load_from_disk
    from transformers import DataCollatorWithPadding

    train_ds = load_from_disk(os.path.join(config.data_dir))

    # 数据 collate：动态 padding，返回 pt tensors
    collate_fn = DataCollatorWithPadding(
        tokenizer=tokenizer, padding=True, return_tensors="pt"
    )

    if world_size > 1:
        train_sampler = DistributedSampler(
            train_ds, num_replicas=world_size, rank=rank, shuffle=True
        )
        train_loader = DataLoader(
            train_ds, batch_size=config.batch_size, sampler=train_sampler,
            num_workers=4, pin_memory=True, drop_last=True,
            collate_fn=collate_fn,
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=config.batch_size, shuffle=True,
            num_workers=4, pin_memory=True, drop_last=True,
            collate_fn=collate_fn,
        )

    # 计算真实训练步数：统一按 optimizer step 口径统计
    steps_per_epoch = math.ceil(len(train_loader) / config.grad_accum)
    total_steps = steps_per_epoch * config.epochs

    if not config.deepspeed:
        lr_scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * config.warmup_ratio),
            num_training_steps=total_steps,
        )

    # ---- 6. 初始化 NPU 监控 ----
    model_param_count = sum(p.numel() for p in model.parameters())
    monitor = NPUMonitor(
        log_dir=config.profiling_dir,
        model_params=model_param_count,
        is_moe=config.is_moe,
        active_params=config.active_params,
        seq_len=config.max_length,
        batch_size=config.batch_size,
    )

    # ---- 6.5 初始化 SwanLab（仅 rank 0，避免多进程重复上报） ----
    swanlab_run = None
    if rank == 0 and config.swanlab_enabled:
        import swanlab
        swanlab_run = swanlab.init(
            project=config.swanlab_project,
            experiment_name=config.swanlab_experiment_name,
            mode=config.swanlab_mode,
            description=config.swanlab_description,
            config={
                "model_path": config.model_path,
                "is_moe": config.is_moe,
                "active_params": config.active_params,
                "lora_rank": config.lora_rank,
                "lora_alpha": config.lora_alpha,
                "lora_dropout": config.lora_dropout,
                "lora_target": config.lora_target,
                "epochs": config.epochs,
                "batch_size": config.batch_size,
                "grad_accum": config.grad_accum,
                "lr": config.lr,
                "warmup_ratio": config.warmup_ratio,
                "weight_decay": config.weight_decay,
                "max_length": config.max_length,
                "world_size": world_size,
                "deepspeed": config.deepspeed is not None,
                "total_steps": total_steps,
                "peak_flops_per_card_tflops": 800,
            },
        )
        print(f"  SwanLab: {config.swanlab_project}/{config.swanlab_experiment_name}")
        if hasattr(swanlab_run, 'url'):
            print(f"  SwanLab URL: {swanlab_run.url}")

    def log_to_swanlab(metrics: dict, step: int):
        """向 SwanLab 上报指标的便捷方法（仅 rank 0）"""
        if swanlab_run is not None:
            import swanlab
            swanlab.log(metrics, step=step)

    # ---- 7. 训练循环 ----
    micro_step = 0
    optimizer_step = 0
    best_loss = float("inf")

    for epoch in range(config.epochs):
        if world_size > 1:
            train_sampler.set_epoch(epoch)
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        accum_forward_time = 0.0
        accum_backward_time = 0.0
        accum_optimizer_time = 0.0
        accum_comm_time = 0.0
        accum_dataloader_time = 0.0
        accum_loss = 0.0
        accum_micro_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            micro_step += 1
            data_load_end = time.time()

            # 移动数据到 NPU
            input_ids = batch["input_ids"].to(f"npu:{local_rank}")
            attention_mask = batch["attention_mask"].to(f"npu:{local_rank}")
            labels = batch["labels"].to(f"npu:{local_rank}")

            # ---- Forward ----
            torch.npu.synchronize()
            fwd_start = time.time()
            if config.deepspeed:
                outputs = model_engine(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss
            else:
                loss = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                ).loss / config.grad_accum
            torch.npu.synchronize()
            fwd_end = time.time()
            accum_forward_time += fwd_end - fwd_start

            # ---- Backward ----
            bwd_start = time.time()
            loss.backward()
            torch.npu.synchronize()
            bwd_end = time.time()
            accum_backward_time += bwd_end - bwd_start

            # ---- Optimizer Step ----
            opt_start = time.time()
            comm_start = time.time()
            should_step = (
                (batch_idx + 1) % config.grad_accum == 0
                or (batch_idx + 1) == len(train_loader)
            )

            if should_step:
                if config.deepspeed:
                    model_engine.step()
                else:
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

            comm_end = time.time()
            opt_end = time.time()
            accum_comm_time += comm_end - comm_start
            accum_optimizer_time += opt_end - opt_start

            current_loss = loss.item() * config.grad_accum
            epoch_loss += current_loss
            num_batches += 1
            accum_loss += current_loss
            accum_micro_batches += 1
            accum_dataloader_time += (
                data_load_end - getattr(train_loader, '_data_load_start', data_load_end)
            )

            # ---- 采集 NPU 指标 ----
            if should_step:
                optimizer_step += 1
                step_loss = accum_loss / max(accum_micro_batches, 1)

                if optimizer_step % config.log_steps == 0 and rank == 0:
                    record = monitor.collect_step(
                        step=optimizer_step,
                        rank=local_rank,
                        world_size=world_size,
                        grad_accum_steps=accum_micro_batches,
                        loss=step_loss,
                        lr=lr_scheduler.get_last_lr()[0] if not config.deepspeed else 0,
                        forward_time=accum_forward_time,
                        backward_time=accum_backward_time,
                        optimizer_time=accum_optimizer_time,
                        comm_time=accum_comm_time,
                        data_load_time=accum_dataloader_time,
                    )
                    avg_loss = epoch_loss / num_batches
                    print(
                        f"Step {optimizer_step}/{total_steps} | "
                        f"Loss: {record['loss']:.4f} (avg {avg_loss:.4f}) | "
                        f"MFU: {record.get('mfu_pct', 'N/A')}% | "
                        f"Tokens/s/card: {record.get('tokens_per_sec_per_card', 'N/A')} | "
                        f"HBM: {record.get('npu_memory_allocated_gb', 'N/A')} GB | "
                        f"AI-Core: {record.get('aicore_util_pct', 'N/A')}% | "
                        f"Comm: {record.get('pct_comm', 'N/A')}%"
                    )
                    # ---- 上报 SwanLab ----
                    log_to_swanlab({
                        "train/loss": record["loss"],
                        "train/avg_loss": avg_loss,
                        "train/learning_rate": record["learning_rate"],
                        "train/micro_step": micro_step,
                        "train/optimizer_step": optimizer_step,
                        "perf/mfu_pct": record.get("mfu_pct", 0),
                        "perf/tokens_per_sec_per_card": record.get("tokens_per_sec_per_card", 0),
                        "perf/step_time_s": record.get("time_total_step_s", 0),
                        "npu/hbm_allocated_gb": record.get("npu_memory_allocated_gb", 0),
                        "npu/hbm_reserved_gb": record.get("npu_memory_reserved_gb", 0),
                        "npu/aicore_util_pct": record.get("aicore_util_pct", 0),
                        "npu/npu_memory_util_pct": record.get("npu_memory_util_pct", 0),
                        "timing/forward_s": record.get("time_forward_s", 0),
                        "timing/backward_s": record.get("time_backward_s", 0),
                        "timing/optimizer_s": record.get("time_optimizer_s", 0),
                        "timing/comm_s": record.get("time_comm_s", 0),
                        "timing/dataloader_s": record.get("time_dataloader_s", 0),
                        "timing/pct_forward": record.get("pct_forward", 0),
                        "timing/pct_backward": record.get("pct_backward", 0),
                        "timing/pct_comm": record.get("pct_comm", 0),
                        "achieved_tflops": record.get("achieved_tflops", 0),
                    }, step=optimizer_step)

                # ---- 保存 Checkpoint ----
                if optimizer_step % config.save_steps == 0 and rank == 0:
                    save_path = os.path.join(config.output_dir, f"checkpoint-{optimizer_step}")
                    if config.deepspeed:
                        model_engine.save_pretrained(save_path)
                    else:
                        # 单卡无 DDP 时直接用 model；DDP 时用 model.module
                        to_save = model.module if hasattr(model, "module") else model
                        to_save.save_pretrained(save_path)
                    tokenizer.save_pretrained(save_path)
                    print(f"[Checkpoint] Saved to {save_path}")

                accum_forward_time = 0.0
                accum_backward_time = 0.0
                accum_optimizer_time = 0.0
                accum_comm_time = 0.0
                accum_dataloader_time = 0.0
                accum_loss = 0.0
                accum_micro_batches = 0

        # Epoch 结束
        avg_epoch_loss = epoch_loss / max(num_batches, 1)
        if rank == 0:
            print(f"\nEpoch {epoch+1}/{config.epochs} | Avg Loss: {avg_epoch_loss:.4f}")
            log_to_swanlab({
                "epoch/avg_loss": avg_epoch_loss,
                "epoch/num": epoch + 1,
            }, step=optimizer_step)

    # ---- 8. 保存最终模型 ----
    if rank == 0:
        final_path = os.path.join(config.output_dir, "final")
        if config.deepspeed:
            model_engine.save_pretrained(final_path)
        else:
            to_save = model.module if hasattr(model, "module") else model
            to_save.save_pretrained(final_path)
        tokenizer.save_pretrained(final_path)
        print(f"[Final] Saved to {final_path}")

    # ---- 9. 保存监控数据 ----
    if rank == 0:
        monitor.save()
        monitor.print_summary()

        # 保存训练结果摘要（JSON，供实验记录表填写）
        result = {
            "config_file": args.config,
            "model_path": config.model_path,
            "is_moe": config.is_moe,
            "lora_rank": config.lora_rank,
            "lora_alpha": config.lora_alpha,
            "batch_size": config.batch_size,
            "grad_accum": config.grad_accum,
            "lr": config.lr,
            "epochs": config.epochs,
            "max_length": config.max_length,
            "world_size": world_size,
            "total_steps": total_steps,
            "optimizer_steps_completed": optimizer_step,
            "micro_steps_processed": micro_step,
            "final_loss": avg_epoch_loss,
            "npu_summary": monitor.summary(),
            "timestamp": datetime.now().isoformat(),
        }
        result_path = Path(config.output_dir) / "train_result.json"
        result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"[Result] Saved to {result_path}")

    # ---- 10. 结束 SwanLab 实验 ----
    if swanlab_run is not None:
        import swanlab
        swanlab.finish()
        print("[SwanLab] Experiment finished, view at https://swanlab.cn")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()