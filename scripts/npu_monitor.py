import time
import json
import os
import subprocess
import torch
import torch_npu
from pathlib import Path
from datetime import datetime
from typing import Optional

_NL = chr(10)


def _detect_npu_id(rank: int) -> int:
    """
    自动探测当前 rank 对应的 NPU ID（即 npu-smi -i 的参数）。
    修复：优先抓取物理真实的 NPU ID 列表，解决 Docker 容器内逻辑 ID 与物理 ID 不匹配的问题。
    """
    valid_npu_ids = []

    # 方式1：通过 npu-smi info -l 获取真实存在的物理 NPU ID
    try:
        proc = subprocess.run(
            ["npu-smi", "info", "-l"], capture_output=True, text=True, timeout=5
        )
        for line in proc.stdout.splitlines():
            if line.strip().startswith("NPU ID") and ":" in line:
                val = line.split(":", 1)[1].strip()
                if val.isdigit() and int(val) not in valid_npu_ids:
                    valid_npu_ids.append(int(val))
    except Exception:
        pass

    # 方式2：备选解析 npu-smi -m
    if not valid_npu_ids:
        try:
            proc = subprocess.run(
                ["npu-smi", "info", "-m"], capture_output=True, text=True, timeout=5
            )
            for line in proc.stdout.splitlines():
                if line.strip().startswith("NPU ID") and ":" in line:
                    val = line.split(":", 1)[1].strip()
                    if val.isdigit() and int(val) not in valid_npu_ids:
                        valid_npu_ids.append(int(val))
        except Exception:
            pass

    # 方式3：结合 ASCEND_VISIBLE_DEVICES 做逻辑 ID 到物理 ID 的映射
    avd = os.environ.get("ASCEND_VISIBLE_DEVICES", "")
    if avd:
        try:
            parts = [int(x.strip()) for x in avd.replace(",", " ").split() if x.strip().isdigit()]
            if 0 <= rank < len(parts):
                target_id = parts[rank]
                # 场景 A: 环境变量写的就是真实物理 ID
                if target_id in valid_npu_ids:
                    return target_id
                # 场景 B: 环境变量是逻辑 ID (如 0)，映射到实际可用的物理列表
                if valid_npu_ids and target_id < len(valid_npu_ids):
                    return valid_npu_ids[target_id]
                return target_id
        except Exception:
            pass

    # 如果没有配置环境变量，但探测到了物理卡，按 rank 取余轮询
    if valid_npu_ids:
        return valid_npu_ids[rank % len(valid_npu_ids)]

    # 终极回退
    return rank


class NPUMonitor:
    """每个训练 step 采集一次 NPU 状态"""

    def __init__(
        self,
        log_dir: str = "profiling",
        model_params: int = 9_000_000_000,
        is_moe: bool = False,
        active_params: Optional[int] = None,
        peak_flops_per_card: float = 800e12,
        seq_len: int = 1024,
        batch_size: int = 8,
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.model_params = model_params
        self.is_moe = is_moe
        self.active_params = active_params or model_params
        self.peak_flops = peak_flops_per_card
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.flops_per_token = 6 * self.active_params
        self.records = []
        self._npu_id_cache: dict = {}

    def _get_npu_id(self, rank: int) -> int:
        if rank not in self._npu_id_cache:
            self._npu_id_cache[rank] = _detect_npu_id(rank)
        return self._npu_id_cache[rank]

    # ------------------------------------------------------------------
    # 解析 npu-smi info -t usages -i <NPU_ID> [-c <ChipID>]
    # ------------------------------------------------------------------
    def _query_npu_smi(self, rank: int) -> dict:
        npu_id = self._get_npu_id(rank)
        result = {"aicore_util_pct": None, "npu_memory_util_pct": None}

        try:
            # 先用 -c 0 直接查目标 Chip（910C 支持 -c）
            proc = subprocess.run(
                ["npu-smi", "info", "-t", "usages", "-i", str(npu_id), "-c", "0"],
                capture_output=True, text=True, timeout=8,
            )
            out = proc.stdout + proc.stderr

            # 若 -c 不支持，去掉 -c 重试
            if "Invalid" in out or "Error" in out:
                proc = subprocess.run(
                    ["npu-smi", "info", "-t", "usages", "-i", str(npu_id)],
                    capture_output=True, text=True, timeout=8,
                )
                out = proc.stdout + proc.stderr

            # 调试：打印原始输出（仅首次）
            if not hasattr(self, "_debug_printed"):
                print(f"[NPUMonitor DEBUG] npu-smi output for NPU ID {npu_id}:")
                # 打印前 500 字符避免刷屏，遇到异常可以直接看日志
                print(out[:500])
                self._debug_printed = True

            # 逐行解析：匹配 "Aicore Usage Rate" 和 "HBM Usage Rate"
            for line in out.splitlines():
                ls = line.strip()
                if not ls or ls.startswith("="):
                    continue
                
                if "Aicore Usage Rate" in ls and ":" in ls:
                    try:
                        val = ls.split(":", 1)[1].strip()
                        val = val.replace("%", "").strip()
                        if val and val != "-":
                            result["aicore_util_pct"] = float(val)
                    except (ValueError, IndexError):
                        pass
                elif "HBM Usage Rate" in ls and ":" in ls:
                    try:
                        val = ls.split(":", 1)[1].strip()
                        val = val.replace("%", "").strip()
                        if val and val != "-":
                            result["npu_memory_util_pct"] = float(val)
                    except (ValueError, IndexError):
                        pass

        except Exception as e:
            result["npu_smi_error"] = str(e)

        return result

    # ------------------------------------------------------------------
    # 每个 step 采集入口
    # ------------------------------------------------------------------
    def collect_step(
        self,
        step: int,
        rank: int = 0,
        world_size: int = 1,
        grad_accum_steps: int = 1,
        loss: float = 0.0,
        lr: float = 0.0,
        forward_time: float = 0.0,
        backward_time: float = 0.0,
        optimizer_time: float = 0.0,
        comm_time: float = 0.0,
        data_load_time: float = 0.0,
    ):
        record = {
            "timestamp": datetime.now().isoformat(),
            "step": step,
            "rank": rank,
            "world_size": world_size,
            "loss": loss,
            "learning_rate": lr,
        }

        # ---- 1. 显存（torch_npu API） ----
        record["npu_memory_allocated_gb"] = round(
            torch.npu.memory_allocated(rank) / 1024 ** 3, 2
        )
        record["npu_memory_reserved_gb"] = round(
            torch.npu.memory_reserved(rank) / 1024 ** 3, 2
        )
        record["npu_max_memory_allocated_gb"] = round(
            torch.npu.max_memory_allocated(rank) / 1024 ** 3, 2
        )

        # ---- 2. AI-Core 利用率 + HBM 利用率（npu-smi） ----
        npu_smi_result = self._query_npu_smi(rank)
        
        # [安全拦截] 将 None 强制回退为 0.0，避免 SwanLab/Wandb 类型错误崩溃
        record["aicore_util_pct"] = (
            npu_smi_result["aicore_util_pct"] 
            if npu_smi_result["aicore_util_pct"] is not None else 0.0
        )
        record["npu_memory_util_pct"] = (
            npu_smi_result["npu_memory_util_pct"] 
            if npu_smi_result["npu_memory_util_pct"] is not None else 0.0
        )
        
        if "npu_smi_error" in npu_smi_result:
            record["npu_smi_error"] = npu_smi_result["npu_smi_error"]

        # ---- 3. 耗时分解 ----
        total_step_time = (
            forward_time + backward_time + optimizer_time + comm_time + data_load_time
        )
        record["time_forward_s"] = round(forward_time, 4)
        record["time_backward_s"] = round(backward_time, 4)
        record["time_optimizer_s"] = round(optimizer_time, 4)
        record["time_comm_s"] = round(comm_time, 4)
        record["time_dataloader_s"] = round(data_load_time, 4)
        record["time_total_step_s"] = round(total_step_time, 4)

        if total_step_time > 0:
            record["pct_forward"] = round(forward_time / total_step_time * 100, 1)
            record["pct_backward"] = round(backward_time / total_step_time * 100, 1)
            record["pct_optimizer"] = round(optimizer_time / total_step_time * 100, 1)
            record["pct_comm"] = round(comm_time / total_step_time * 100, 1)
            record["pct_dataloader"] = round(data_load_time / total_step_time * 100, 1)

        # ---- 4. 吞吐量 ----
        effective_batch = self.batch_size * grad_accum_steps * world_size
        tokens_per_step = effective_batch * self.seq_len
        if total_step_time > 0:
            record["tokens_per_sec"] = round(tokens_per_step / total_step_time, 0)
            record["tokens_per_sec_per_card"] = round(
                tokens_per_step / total_step_time / world_size, 0
            )
            record["samples_per_sec"] = round(effective_batch / total_step_time, 2)

        # ---- 5. MFU ----
        if total_step_time > 0:
            sustained_flops = self.flops_per_token * tokens_per_step
            peak_flops_total = self.peak_flops * world_size
            record["mfu_pct"] = round(
                sustained_flops / peak_flops_total / total_step_time * 100, 2
            )
            record["achieved_tflops"] = round(
                sustained_flops / total_step_time / 1e12, 2
            )

        self.records.append(record)
        return record

    # ------------------------------------------------------------------
    # 保存 / 统计
    # ------------------------------------------------------------------
    def save(self, filename: str = "npu_metrics.jsonl"):
        out_path = self.log_dir / filename
        with out_path.open("w", encoding="utf-8") as f:
            for r in self.records:
                f.write(json.dumps(r, ensure_ascii=False) + _NL)
        print(f"[NPUMonitor] Saved {len(self.records)} records to {out_path}")

    def summary(self) -> dict:
        if not self.records:
            return {}
        import statistics
        metrics = {}
        for key in [
            "loss", "npu_memory_allocated_gb", "aicore_util_pct",
            "tokens_per_sec_per_card", "mfu_pct", "time_total_step_s",
            "pct_comm",
        ]:
            vals = [
                r[key] for r in self.records
                if key in r and r[key] is not None
            ]
            if vals:
                metrics[key] = {
                    "mean": round(statistics.mean(vals), 4),
                    "min": round(min(vals), 4),
                    "max": round(max(vals), 4),
                    "final": round(vals[-1], 4),
                }
        return metrics

    def print_summary(self):
        s = self.summary()
        print(_NL + "=" * 60)
        print("NPU Training Summary")
        print("=" * 60)
        for k, v in s.items():
            print(f"  {k:30s}: {v}")
        print("=" * 60)