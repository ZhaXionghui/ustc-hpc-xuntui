# 🚀 Qwen3.5-2B 昇腾910C LoRA微调快速入门

> **适合人群**：HPC初学者 | **预计时间**：2-3小时 | **难度**：⭐⭐⭐☆☆

大家好！欢迎来到 **中国科学技术大学 HPC 训练营**！本教程将手把手教你如何在**华为昇腾910C NPU** 上微调 **Qwen3.5-2B** 模型。从单机单卡到双机四卡，带你玩转大模型微调！🎯

---

## 📋 目录

- [🎯 什么是 LoRA 微调？](#-什么是-lora-微调)
- [⚙️ 环境准备](#️-环境准备)
- [📊 实验一：单机单卡（入门必做）](#-实验一单机单卡入门必做)
- [🚀 实验二：单机双卡（进阶）](#-实验二单机双卡进阶)
- [🌌 实验三：双机四卡（高手挑战）](#-实验三双机四卡高手挑战)
- [📈 结果评测](#-结果评测)
- [🔧 常见问题](#-常见问题)
- [📚 附录](#-附录)

---

## 🎯 什么是 LoRA 微调？

想象一下：你有一个超强的预训练模型（Qwen3.5-2B），但它不熟悉你的专业领域（比如数学题）。**全参数微调**就像把整个模型重新训练一遍，太费算力了！💸

**LoRA（Low-Rank Adaptation）** 则是"四两拨千斤"：
- ✅ 只训练**极少量参数**（0.1%~1%）
- ✅ 保持原模型**99%+ 性能**
- ✅ 训练速度**快 3-5 倍**
- ✅ 显存占用**降低 60%**

> **类比**：就像给汽车加装涡轮增压器，而不是重新造一台发动机！🚗💨

---

## ⚙️ 环境准备

### 1. 硬件要求

| 实验场景 | NPU 数量 | 内存要求 | 预计训练时间 |
|---------|----------|---------|-------------|
| 单机单卡 | 1×昇腾910C | 32GB | ~30分钟 |
| 单机双卡 | 2×昇腾910C | 64GB | ~20分钟 |
| 双机四卡 | 4×昇腾910C | 128GB | ~15分钟 |

### 2. 软件环境

- 安装 uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version
```
- 创建项目目录

```bash
mkdir -p /tmp/zxh/{models,output}
mkdir -p /user_mount/llm/{data/math_hard,logs,config,scripts,eval_results,profiling}
cd /user_mount/llm
```

- 安装 PyTorch + torch_npu（手动 wheel）

```bash
mkdir -p extra_software
cd extra_software

# torch 2.9.0 CPU版（AArch64）
wget https://download.pytorch.org/whl/cpu/torch-2.9.0%2Bcpu-cp311-cp311-manylinux_2_28_aarch64.whl

# torch_npu 2.9.0（对应 CANN 8.5.0 + PyTorch 2.9.0）
wget https://gitcode.com/Ascend/pytorch/releases/download/v7.3.0-pytorch2.9.0/torch_npu-2.9.0-cp311-cp311-manylinux_2_28_aarch64.whl

cd ..
cat >> pyproject.toml << 'EOF'

[tool.uv.sources]
torch = { path = "extra_software/torch-2.9.0+cpu-cp311-cp311-manylinux_2_28_aarch64.whl" }
torch-npu = { path = "extra_software/torch_npu-2.9.0-cp311-cp311-manylinux_2_28_aarch64.whl" }
EOF

source .venv/bin/activate
uv add torch torch-npu
uv add torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cpu
```
- 安装微调依赖

```bash
# 核心依赖（含 pyyaml 用于读取训练配置文件）
uv add transformers peft deepspeed accelerate datasets sentencepiece pyyaml swanlab
```

- 配置 SwanLab 实验追踪

SwanLab 用于训练过程的**实时可视化监控**——Loss 曲线、学习率、NPU 指标、MFU 等全部在 Web 看板中展示，支持多实验对比。

```bash
# 注册并登录 SwanLab（官网：https://swanlab.cn）
swanlab login
# 按提示粘贴 API Key（从 https://swanlab.cn/settings 获取）
# 登录一次后持久保存，后续无需重复操作
```
（无法连接 SwanLab 云端时），使用**本地离线模式**：

```bash
# 无需登录，数据保存在 ./swanlog 目录
# 训练完成后可通过 swanlab watch 离线查看看板
```
- 验证环境

```bash
python -c "
import torch, torch_npu
print(f'torch: {torch.__version__}')
print(f'torch_npu: {torch_npu.__version__}')
print(f'npu available: {torch_npu.npu.is_available()}')
print(f'npu count: {torch_npu.npu.device_count()}')

# 基础算子测试
a = torch.randn(3, 4).npu()
print(f'npu tensor: {a + a}')
"
```
**期望输出：**
```
torch: 2.9.0+cpu
torch_npu: 2.9.0
npu available: True
npu count: 8
npu tensor: tensor(...)
```

### 3. 项目结构

```
USTC-hpc-xuntui/
├── README.md              # 本文件
├── config/               # 配置文件
│   ├── train_1card_2B.yaml      # 单机单卡训练配置
│   ├── train_2card_2B.yaml      # 单机双卡训练配置
│   ├── train_2node_4card_2B.yaml  # 双机四卡训练配置
│   ├── eval_base_2B.yaml         # Baseline 评测配置
│   ├── eval_lora_2B_1card.yaml  # 单卡 LoRA 评测配置
│   └── ds_z2.json               # DeepSpeed ZeRO-2 配置
├── scripts/              # 训练脚本
│   ├── train_lora.py            # 主训练脚本
│   ├── prepare_math.py          # 数据预处理
│   ├── eval_math_hard.py       # 模型评测
│   └── npu_monitor.py          # NPU 监控
├── data/                 # 数据目录（自动创建）
├── output/               # 输出目录（自动创建）
└── logs/                # 日志目录（自动创建）
```

---

## 📊 实验一：单机单卡（入门必做）

### 🎯 实验目标

- 理解 LoRA 微调的完整流程
- 成功在单张 NPU 上微调 Qwen3.5-2B
- 对比微调前后的模型性能

### 📝 步骤 1：准备数据

```bash
# 进入项目目录
cd /path/to/project/USTC-hpc-xuntui

# 下载并预处理 GSM8K 数学数据集
export HF_ENDPOINT=https://hf-mirror.com
uv run scripts/download_math.py
# 为 Qwen3.5-2B 准备数据
uv run scripts/prepare_math.py --config config/prepare_math_2B.yaml
```

**预期输出**：
```
✅ GSM8K 数据集下载完成！
✅ 训练集：7,473 条
✅ 验证集：1,319 条
✅ 数据已保存到 data/gsm8k/
```

### 📝 步骤 2：开始训练

```bash
cd /path/to/project/USTC-hpc-xuntui
source .venv/bin/activate
# 显式绑定到物理卡 NPU 0 的第一个 Chip 上
export ASCEND_RT_VISIBLE_DEVICES=0
export HCCL_SOCKET_IFNAME=eth0

# 清理残留分布式变量
unset LOCAL_RANK LOCAL_WORLD_SIZE RANK WORLD_SIZE MASTER_ADDR MASTER_PORT NNODES NODE_RANK
# 启动训练
uv run scripts/train_lora.py \
  --config config/train_math_hard_2B_1card.yaml \
  2>&1 | tee logs/train_math_hard_2B_1card_$(date +%Y%m%d_%H%M%S).log
```

**训练过程监控**：
```bash
# 新开一个终端，监控 NPU 使用率
watch -n 1 "npu-smi info -t usages -i 0 -c 0"
```

### 📝 步骤 3：训练完成

**输出文件说明**：
```
output/2B_1card/
├── adapter_model.bin          # LoRA 权重
├── adapter_config.json        # LoRA 配置
├── trainer_state.json         # 训练状态（用于 SwanLab 可视化）
└── training_args.bin         # 训练参数
```

### 📝 步骤 4：评测模型

```bash
# 评测 Baseline 模型（微调前），使用四卡并行评测
uv run torchrun --nproc_per_node=4 scripts/eval_math_hard.py --config config/eval_math_hard_base_2B.yaml

# 评测 LoRA 微调后的模型，使用四卡并行评测
uv run torchrun --nproc_per_node=4 scripts/eval_math_hard.py --config config/eval_math_hard_lora_2B_1card.yaml
```

## 🚀 实验二：单机四卡（进阶）

### 🎯 实验目标

- 学习使用 **DeepSpeed ZeRO-2** 进行多卡并行
- 理解 **分布式训练** 的基本原理
- 对比单卡 vs 四卡的训练速度

### 📝 核心概念：DeepSpeed ZeRO-2

**ZeRO（Zero Redundancy Optimizer）** 是微软开发的分布式训练优化器：

| 阶段 | 优化内容 | 显存节省 | 通信开销 |
|------|---------|---------|---------|
| ZeRO-1 | 优化器状态分片 | 4× | 低 |
| **ZeRO-2** | 优化器状态+梯度分片 | **8×** | 中 |
| ZeRO-3 | 优化器状态+梯度+参数分片 | 64× | 高 |

> **选择 ZeRO-2 的原因**：在 2B 模型上，ZeRO-2 能在四卡上实现**近线性加速**，而 ZeRO-3 的通信开销反而会降低速度。

### 📝 步骤 1：启动训练

```bash
uv run deepspeed --include localhost:0,1,2,3,4,5,6,7 scripts/train_lora.py \
  --config config/train_math_hard_4card_2B.yaml \
  2>&1 | tee logs/train_math_hard_4card_2B_$(date +%Y%m%d_%H%M%S).log
```

**关键参数解读**：
- `--nproc_per_node=2`：指定每张机器使用 2 张 NPU
- `--master_port=29500`：主进程通信端口
- `deepspeed: "config/ds_z2.json"`：启用 DeepSpeed ZeRO-2


## 🌌 实验三：双机四卡

### 🎯 实验目标

- 掌握 **多机多卡分布式训练**
- 理解 **NCCL** 通信原理
- 处理 **跨节点网络** 问题

### 📝 核心概念：多机训练架构

```
┌─────────────────────────────────────────────────────┐
│                   NCCL 通信环                      │
├─────────────────────────────────────────────────────┤
│  Node 0 (Master)          Node 1 (Worker)         │
│  ┌─────────┐             ┌─────────┐             │
│  │ NPU 0   │◄──────────►│ NPU 2   │             │
│  │ NPU 1   │◄──────────►│ NPU 3   │             │
│  └─────────┘             └─────────┘             │
│  Rank 0,1                 Rank 2,3                │
└─────────────────────────────────────────────────────┘
```

**关键组件**：
- **NCCL**（NVIDIA Collective Communications Library）：GPU/NPU 通信库
- **Rank**：每个 NPU 的唯一 ID（0~3）
- **Master Port**：主节点通信端口（默认 29500）

### 📝 步骤 1：配置节点信息&启动训练

![](img/example-2nodes.png)


在 **主节点（Master Node）** 上：
```bash
#ip route get 10.244.26.145
#local 10.244.26.145 dev lo src 10.244.26.145 uid 0 
#    cache <local>

export MASTER_ADDR=10.244.26.145
export MASTER_PORT=29500
export HCCL_SOCKET_IFNAME=eth0
uv run torchrun \
  --nproc_per_node=4 \
  --nnodes=2 \
  --node_rank=0 \
  --master_addr=$MASTER_ADDR \
  --master_port=$MASTER_PORT \
  scripts/train_lora.py --config config/train_math_hard_4card_2B.yaml \
  2>&1 | tee logs/train_math_hard_4card_2B_master_$(date +%Y%m%d_%H%M%S).log
```

在 **worker-0**（工作节点）上：
```bash
# 设置环境变量（指向主节点）
export MASTER_ADDR="10.123.45.67"    # Node 0 的 IP
export MASTER_PORT="29500"
export NODE_RANK=1                    # 当前节点编号
export NNODES=2
export NPROC_PER_NODE=2
uv run torchrun \
  --nproc_per_node=2 \
  --nnodes=2 \
  --node_rank=1 \
  --master_addr=$MASTER_ADDR \
  --master_port=$MASTER_PORT \
  scripts/train_lora.py --config config/train_math_hard_4card_2B.yaml \
  2>&1 | tee logs/train_math_hard_4card_2B_worker_$(date +%Y%m%d_%H%M%S).log
```

## 📚 附录

### A. 联系方式
- 📧 **邮箱**：zhaxionghui@qq.com

> **祝你在 HPC 和大模型的世界里玩得开心！** 🚀🔥
