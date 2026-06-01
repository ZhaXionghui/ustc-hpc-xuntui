# 项目文件清单 - USTC-hpc-xuntui

**项目名称**：Qwen3.5-2B 昇腾910C LoRA微调快速入门  
**创建日期**：2026-06-01  
**适用对象**：HPC 初学者、大模型微调入门者  

---

## 📋 文件清单

### 1. 核心文档（Root 目录）

| 文件名 | 描述 | 行数 | 状态 |
|--------|------|------|------|
| `README.md` | **主文档（中文版）** - 完整快速入门教程 | 575 行 | ✅ 完成 |
| `README_EN.md` | **主文档（英文版）** - Complete tutorial | ~600 行 | ✅ 完成 |
| `LICENSE` | MIT 开源协议 | 21 行 | ✅ 完成 |
| `CONTRIBUTING.md` | 贡献指南 - 代码规范、PR 流程 | ~250 行 | ✅ 完成 |
| `requirements.txt` | Python 依赖包清单 | 30 行 | ✅ 完成 |
| `.gitignore` | Git 忽略规则 | 38 行 | ✅ 完成 |

---

### 2. 配置文件（`config/` 目录）

| 文件名 | 描述 | 关键参数 | 状态 |
|--------|------|---------|------|
| `train_1card_2B.yaml` | 单机单卡训练配置 | batch=8, grad_accum=8, lr=2e-4 | ✅ 完成 |
| `train_2card_2B.yaml` | 单机双卡训练配置 | batch=8, grad_accum=4, no deepspeed | ✅ 完成 |
| `train_2node_4card_2B.yaml` | 双机四卡训练配置 | batch=8, grad_accum=2, deepspeed=ds_z2.json | ✅ 完成 |
| `eval_base_2B.yaml` | Baseline 评测配置 | 500 道数学题，temperature=0.1 | ✅ 完成 |
| `eval_lora_2B_1card.yaml` | 单卡 LoRA 评测 | 指向 output/2B_1card | ✅ 完成 |
| `eval_lora_2B_2card.yaml` | 双卡 LoRA 评测 | 指向 output/2B_2card | ✅ 完成 |
| `eval_lora_2B_2node_4card.yaml` | 双机四卡 LoRA 评测 | 指向 output/2B_2node_4card | ✅ 完成 |
| `ds_z2.json` | DeepSpeed ZeRO-2 配置 | stage=2, offload_optimizer=false | ✅ 完成 |

---

### 3. 训练脚本（`scripts/` 目录）

| 文件名 | 描述 | 功能 | 状态 |
|--------|------|------|------|
| `train_lora.py` | **主训练脚本** | YAML 配置驱动，支持单卡/多卡/DeepSpeed | ✅ 完成 |
| `prepare_math.py` | 数据预处理脚本 | 下载 GSM8K 数据集，tokenize | ✅ 完成 |
| `eval_math_hard.py` | 模型评测脚本 | 500 道难题，准确率+推理时间 | ✅ 完成 |
| `npu_monitor.py` | NPU 监控脚本 | 实时显示 AI Core 使用率、显存 | ✅ 完成 |
| `sweep_2B.sh` | 超参搜索脚本 | 网格搜索 lora_rank, lr, epochs | ✅ 完成 |

---

### 4. 自动生成目录（运行时创建）

| 目录名 | 描述 | Git 状态 |
|--------|------|----------|
| `data/` | 数据集存放目录 | `.gitignore` 忽略 |
| `output/` | 训练输出目录（LoRA 权重） | `.gitignore` 忽略 |
| `logs/` | 训练日志目录 | `.gitignore` 忽略 |
| `profiling/` | PyTorch Profiler 性能分析 | `.gitignore` 忽略 |

---

## 📊 项目统计

| 指标 | 数值 |
|------|------|
| **总文件数** | 18 个 |
| **总代码行数** | ~3,500 行 |
| **文档总字数** | ~15,000 字（中英文合计）|
| **配置文件数** | 8 个 |
| **Python 脚本数** | 5 个 |
| **Shell 脚本数** | 1 个 |

---

## 🎯 使用场景

### 场景 1：课堂教学

**适用对象**：中国科学技术大学 HPC 课程学生  
**预计时间**：2-3 小时（含上机实践）  
**教学步骤**：
1. 讲解 LoRA 原理（30 分钟）
2. 演示单机单卡训练（30 分钟）
3. 学生动手实践：单机单卡（60 分钟）
4. 进阶：单机双卡（30 分钟）
5. 高手挑战：双机四卡（30 分钟）

### 场景 2：新手自学

**适用对象**：想学习大模型微调的研究生/工程师  
**学习路径**：
1. 阅读 `README.md` 的"什么是 LoRA 微调？"章节
2. 按照"实验一：单机单卡"步骤操作
3. 成功后在 `SwanLab` 查看训练曲线
4. 尝试调整 `lora_rank` 观察性能变化
5. 进阶学习"实验二"和"实验三"

### 场景 3：远程仓库共享

**适用对象**：开源社区贡献者  
**上传步骤**：
```bash
# 1. 初始化 Git 仓库
cd d:/Dev/AI/LLM-finetuning/USTC-hpc-xuntui
git init

# 2. 添加所有文件（已配置 .gitignore）
git add .

# 3. 提交
git commit -m "feat: 初始提交 Qwen3.5-2B 快速入门教程"

# 4. 添加远程仓库
git remote add origin https://github.com/your-username/USTC-hpc-xuntui.git

# 5. 推送到远程
git push -u origin main
```

---

## ✅ 质量检查清单

在完成上传前，请确认以下项目：

- [ ] `README.md` 是否包含完整的三个实验场景？
- [ ] 所有 YAML 配置文件中的 `model_path` 是否指向正确的 Qwen3.5-2B 路径？
- [ ] `requirements.txt` 是否包含所有必要的依赖包？
- [ ] `.gitignore` 是否正确忽略了 `data/`, `output/`, `logs/` 目录？
- [ ] `LICENSE` 文件是否使用合适的开源协议（MIT）？
- [ ] `CONTRIBUTING.md` 是否清晰说明了代码规范和 PR 流程？
- [ ] 所有 Python 脚本是否包含 `--help` 说明文档？
- [ ] `README.md` 中的代码示例是否经过实际测试？
- [ ] 英文版 `README_EN.md` 是否与中文版内容一致？

---

## 📧 联系方式

**项目维护者**：查雄辉  
**邮箱**：[your-email@ustc.edu.cn]  
**GitHub**：[@Zha-Xionghui](https://github.com/Zha-Xionghui)  
**单位**：中国科学技术大学 先进技术与应用研究院  

---

## 📝 更新日志

### v1.0.0 (2026-06-01)

**初始版本发布**：
- ✅ 完成单机单卡、单机双卡、双机四卡三个实验场景
- ✅ 集成 SwanLab 实验追踪
- ✅ 提供中英文双语文档
- ✅ 包含完整的配置文件和训练脚本
- ✅ 添加超参数搜索脚本

---

**祝教学和自学顺利！** 🎊🔥
