# UI-UX：4B参数量的多模态大模型，如何在UX缺陷诊断上超越Claude-4.5-Sonnet？

## 一句话总结

我们开源了 **UI-UX-4B**——一个专注于移动端UI/UX体验缺陷自动诊断的多模态大语言模型。仅4B参数，在我们提出的UXBench基准上达到 **79.63%** 准确率，大幅超越Claude-4.5-Sonnet（65.50%）和235B的Qwen3-VL-Thinking（58.54%）。

论文已被 **CVPR 2026 Findings** 接收。

---

## 问题：为什么需要自动化UX缺陷诊断？

移动应用的用户体验质量直接影响用户留存和业务转化。但UX缺陷检测长期依赖人工审核——成本高、效率低、标准难统一。

常见的UX缺陷包括：

- 弹窗没有关闭按钮，用户被困住
- 气泡通知遮挡了页面正文或按钮
- 弹窗叠弹窗，交互混乱
- 广告落地页与投放内容不一致
- 服务描述与实际功能不匹配

这些问题看似简单，但要让AI"看一眼截图就能判断"，需要同时具备视觉理解、UI语义推理和UX规范知识。

---

## 我们做了什么

### 1. UXBench：首个面向UX缺陷诊断的视觉语言基准

UXBench包含 **2,000条** VQA评测样本，覆盖 **3个维度、8类任务**：

| 维度 | 任务 | 检测内容 |
|------|------|----------|
| 可用性 | BubbleOcclT | 气泡遮挡文字 |
| 可用性 | BubbleOcclBtn | 气泡遮挡按钮 |
| 可用性 | PopupNoClose | 弹窗无关闭控件 |
| 效率 | PopupBlock | 弹窗阻塞小程序关闭键 |
| 效率 | PopupStack | 多层弹窗叠加 |
| 可信度 | MismatchBadge | 角标与功能不一致 |
| 可信度 | MismatchContent | 服务描述与功能不一致 |
| 可信度 | MismatchFunc | 广告与落地页不一致 |

### 2. UI-UX-4B：任务感知强化学习训练的专用模型

**基座模型**：Qwen3.5-4B

**训练流程**：两阶段

```
Stage 1: SFT（监督微调）
  → LoRA rank=32, 3 epochs, lr=1e-4

Stage 2: GRPO（分组相对策略优化）
  → SAPO loss + 非对称温度
  → 混合奖励：答案准确性 + 推理长度 + 重复惩罚
  → 8次采样/prompt, vLLM加速生成
```

**核心创新——非对称转换奖励（Asymmetric Transition Reward）**：

传统GRPO对正确和错误回答使用相同的温度参数。我们发现UX判断任务中，"确认有缺陷"比"确认无缺陷"更需要谨慎推理。因此设计了非对称温度：

- τ_pos = 1.0（正确回答正常加权）
- τ_neg = 1.15（错误回答额外惩罚）

这让模型学会"宁可多想一步，也不轻易下错误结论"。

### 3. 性能对比

| 模型 | 参数量 | UXBench平均 |
|------|--------|-------------|
| **UI-UX-4B（本文）** | **4B** | **79.63%** |
| Claude-4.5-Sonnet | - | 65.50% |
| Claude-4-Sonnet | - | 62.38% |
| Qwen3-VL-Thinking | 235B | 58.54% |
| MimoVL-0528 | 7B | 54.38% |
| Qwen3-VL-Thinking | 4B | 52.54% |

一个4B的小模型，超越了235B大模型和商业闭源模型，核心原因：

1. **任务特化**：不追求通用能力，专注UX缺陷这一垂直场景
2. **强化学习**：GRPO让模型从"知道答案"进化到"推理出答案"
3. **数据质量**：多轮标注+难例挖掘，覆盖真实线上场景

---

## 开源内容

本次开源包含：

| 内容 | 地址 |
|------|------|
| 模型权重 | HuggingFace: `UI-UX/UI-UX-4B` |
| 评测数据集 | HuggingFace: `UI-UX/UXBench` |
| 代码仓库 | GitHub: `UI-UX/UI-UX` |
| 在线Demo | HuggingFace Spaces |
| 论文PDF | 仓库内 `UI-UX.pdf` |

### 快速体验

```bash
pip install transformers torch accelerate
```

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model = AutoModelForImageTextToText.from_pretrained(
    "UI-UX/UI-UX-4B", dtype="auto", device_map="auto"
)
processor = AutoProcessor.from_pretrained("UI-UX/UI-UX-4B")

# 构造输入
messages = [{"role": "user", "content": [
    {"type": "image", "image": "screenshot.png"},
    {"type": "text", "text": "Core Task: Evaluate whether the pop-up offers an explicit close control.\nOptions:\nA. No pop-up\nB. No close control\nC. Has close control\nOutput Format: $\\boxed{X}$"}
]}]

inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt"
).to(model.device)

output = model.generate(**inputs, max_new_tokens=8192)
print(processor.decode(output[0][len(inputs.input_ids[0]):], skip_special_tokens=True))
```

### vLLM部署（推荐）

```bash
vllm serve UI-UX/UI-UX-4B --port 8000 --max-model-len 16384 \
    --dtype bfloat16 --enable-reasoning --reasoning-parser deepseek_r1
```

然后用标准OpenAI SDK调用即可，适合集成到CI/CD流水线中做自动化UX审查。

---

## 应用场景

1. **App发版前自动审查**：截图批量送检，拦截UX缺陷上线
2. **小程序审核流程**：自动检测弹窗合规性
3. **广告素材审核**：落地页与广告内容一致性检查
4. **竞品分析**：批量扫描竞品截图，定位体验短板

---

## 技术细节速览

**为什么选择4B而不是更大的模型？**

- 推理成本：4B模型单张截图推理仅需~2秒（A100），适合批量场景
- 部署友好：单卡A10/4090即可部署，不需要多卡
- 性能足够：在UX缺陷这个垂直领域，4B+RL已经超越通用大模型

**Thinking模式的作用**

UI-UX-4B会在给出答案前先输出 `<think>...</think>` 推理过程。这不仅提升了准确率，还让诊断结果可解释——审核人员可以看到模型"为什么这么判断"。

**训练框架**

使用 [ms-swift](https://github.com/modelscope/ms-swift) 完成SFT和GRPO训练，支持LoRA + DeepSpeed ZeRO-2，8卡A100约12小时完成全流程训练。

---

## 写在最后

UI-UX是我们在"用AI提升用户体验质量"方向的一次探索。我们相信：

- 垂直场景下，小模型+好数据+强化学习 > 通用大模型
- UX缺陷诊断不应该只是人工审核的补充，而可以成为质量保障的第一道防线

欢迎试用、反馈、贡献代码。如果你的团队也在做类似的事情，欢迎交流合作。

---

**相关链接**

- GitHub：https://github.com/UI-UX/UI-UX
- HuggingFace Model：https://huggingface.co/UI-UX/UI-UX-4B
- HuggingFace Dataset：https://huggingface.co/datasets/UI-UX/UXBench
- 论文：CVPR 2026 Findings

---

*如果觉得有用，欢迎点赞、转发、Star~*
