#!/bin/bash
# 2B 超参搜索（单卡自动串行执行）
# 用法：bash scripts/sweep_2B.sh

set -e

export ASCEND_RT_VISIBLE_DEVICES=0
cd /user_mount/llm

echo "=========================================="
echo "Starting Qwen3.5-2B Hyperparameter Sweep"
echo "=========================================="

# 实验配置列表
declare -a EXPERIMENTS=(
  "train_1card_2B_r8_a16_lr2e4"
  "train_1card_2B_r16_a32_lr2e4"
  "train_1card_2B_r32_a64_lr1e4"
  "train_1card_2B_r16_a32_lr5e4"
  "train_1card_2B_r16_a32_lr1e4"
)

for EXP in "${EXPERIMENTS[@]}"; do
  echo ""
  echo "=========================================="
  echo "Starting experiment: ${EXP}"
  echo "=========================================="
  
  # 训练
  CONFIG="config/${EXP}.yaml"
  echo "Training with config: ${CONFIG}"
  uv run scripts/train_lora.py --config "${CONFIG}" \
    2>&1 | tee "logs/train_${EXP}_$(date +%Y%m%d_%H%M%S).log"
  
  # 评测
  EVAL_CONFIG="config/eval_lora_2B_1card.yaml"
  echo "Evaluating with config: ${EVAL_CONFIG}"
  uv run scripts/eval_math_hard.py --config "${EVAL_CONFIG}" \
    2>&1 | tee "logs/eval_${EXP}_$(date +%Y%m%d_%H%M%S).log"
  
  echo "Completed: ${EXP}"
  echo ""
done

echo "=========================================="
echo "All 2B experiments completed!"
echo "=========================================="
