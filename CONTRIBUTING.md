# 🤝 贡献指南

感谢你对 **Qwen3.5-2B 昇腾910C LoRA微调教程** 的兴趣！

## 📋 如何贡献

### 1. 报告 Bug

发现问题？请先检查 [Issues](https://github.com/your-repo/issues) 是否已有相同问题。

**提交 Issue 时请包含**：
- 🖥️ 硬件环境（NPU 型号、数量）
- 🐍 软件版本（Python, PyTorch, CANN）
- 📄 错误日志（完整报错信息）
- 🔧 复现步骤

### 2. 提交代码

```bash
# 1. Fork 本仓库
git fork https://github.com/your-repo/USTC-hpc-xuntui.git

# 2. 创建分支
git checkout -b fix/npu-monitor-bug

# 3. 提交改动
git commit -m "fix: 修复 npu_monitor.py 在容器环境下 NPU ID 识别错误"

# 4. 推送到你的 Fork
git push origin fix/npu-monitor-bug

# 5. 创建 Pull Request
```

### 3. 改进文档

文档贡献非常欢迎！包括但不限于：
- 📝 修正错别字或语法错误
- 📊 添加更多示例和图表
- 🌍 翻译为其他语言（英文、日文等）
- 💡 补充"常见问题"章节

## 📏 代码规范

### Python 代码
- 遵循 [PEP 8](https://pep8.org/) 规范
- 使用 **4 空格缩进**（禁止 Tab）
- 函数和类需添加 **docstring**
- 变量名使用 **snake_case**，类名使用 **PascalCase**

```python
# ✅ 好的示例
def train_lora_model(config: dict) -> None:
    """
    使用 LoRA 微调 Qwen3.5-2B 模型
    
    Args:
        config: 训练配置字典
    """
    pass

# ❌ 不好的示例
def train(config):
    pass
```

### 配置文件（YAML）
- 使用 **2 空格缩进**
- 添加 **注释说明** 关键参数
- 敏感信息（密码、Token）使用 **环境变量**

```yaml
# ✅ 好的示例
lora_rank: 8          # LoRA 秩（推荐 4~16）
lora_alpha: 16         # 缩放因子（通常为 2×rank）

# ❌ 不好的示例
lora_rank: 8
lora_alpha: 16
```

### 提交信息规范

遵循 [Conventional Commits](https://www.conventionalcommits.org/)：

```
<type>(<scope>): <subject>

[optional body]

[optional footer]
```

**类型（type）**：
- `feat`: 新功能
- `fix`: Bug 修复
- `docs`: 文档更新
- `style`: 代码格式（不影响功能）
- `refactor`: 重构
- `test`: 添加测试
- `chore`: 构建/工具链修改

**示例**：
```
feat(train): 添加梯度检查点功能

- 在 train_lora.py 中添加 gradient_checkpointing 参数
- 默认开启，可降低 50% 显存占用
- 参考：https://arxiv.org/abs/1604.06174

Closes #42
```

## 🧪 测试指南

### 本地测试

```bash
# 1. 单元测试
python -m pytest tests/

# 2. 集成测试（需要 NPU）
python scripts/train_lora.py --config config/train_1card_2B.yaml --dry_run

# 3. 代码风格检查
flake8 scripts/ config/
```

### 测试覆盖率

- 新代码需包含 **单元测试**
- 目标覆盖率：**≥80%**
- 使用 `pytest-cov` 生成覆盖率报告

```bash
pytest --cov=scripts --cov-report=html
```

## 📦 发布流程

### 版本号规则

遵循 [语义化版本](https://semver.org/lang/zh-CN/)：

```
主版本.次版本.修订号
  v1  .0     .0
```

- **主版本**：不兼容的 API 修改
- **次版本**：向下兼容的功能性新增
- **修订号**：向下兼容的问题修正

### 发布检查清单

- [ ] 更新 `CHANGELOG.md`
- [ ] 所有测试通过
- [ ] 文档已更新
- [ ] 版本号已更新
- [ ] Git 标签已创建

```bash
# 创建新版本标签
git tag -a v1.0.0 -m "Release v1.0.0: 初始稳定版本"
git push origin v1.0.0
```

## 💬 社区行为准则

请阅读并遵守 [行为准则](CODE_OF_CONDUCT.md)：

- 🤝 **友善待人**：尊重不同观点和经验水平
- 💡 **建设性反馈**：批评要有理有据，并提供改进建议
- 🚫 **零容忍**：禁止骚扰、歧视或攻击性言论

## 🎉 贡献者名单

感谢以下朋友的贡献（按时间排序）：

<!-- 请在你的 PR 合并后，在这里添加你的名字和 GitHub 账号 -->

- **查雄辉** ([@Zha-Xionghui](https://github.com/Zha-Xionghui)) - 项目发起人
- *（期待你的加入！）*

---

## ❓ 有问题？

- 📧 发送邮件至：[your-email@ustc.edu.cn](mailto:your-email@ustc.edu.cn)
- 💬 加入讨论：[GitHub Discussions](https://github.com/your-repo/discussions)
- 🐛 报告 Bug：[GitHub Issues](https://github.com/your-repo/issues)

**再次感谢你的贡献！** 🎊
