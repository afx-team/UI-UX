<p align="center">
  <img src="assets/logo.png" width="96" alt="UI-UX Logo"/>
</p>
<h1 align="center">UI-UX</h1>
<h3 align="center">面向移动端用户体验的多模态大模型推理：<br/>任务、基准与方法</h3>

<p align="center">
  <a href="./README.md">English</a> | <b>中文</b>
</p>

<p align="center">
  <i>Ruichao Mao, Zhou Fang, Teng Guo, Hao Yang, Yaping Li, Shaohua Peng,<br/>
  Maji Huang, Xiaoyu Lin, Shuoyang Liu, Xuepeng Li, Yuyu Zhang, Hai Rao</i><br/>
  <b>蚂蚁集团（Ant Group）</b>
</p>

<p align="center">
  <a href="https://cvpr.thecvf.com/virtual/2026/poster/41386"><img src="https://img.shields.io/badge/CVPR%202026-Findings-blue" alt="CVPR 2026 Findings"/></a>
  <a href="https://openaccess.thecvf.com/content/CVPR2026F/papers/Mao_Reasoning_for_Mobile_User_Experience_with_Multimodal_LLMs_Task_Benchmark_CVPRF_2026_paper.pdf"><img src="https://img.shields.io/badge/Paper-PDF-red" alt="Paper"/></a>
  <a href="https://huggingface.co/afx-team/UI-UX"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-UI--UX-yellow" alt="Model"/></a>
  <a href="https://mason111-ui-ux.hf.space/"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Space-Demo-orange" alt="Demo"/></a>
  <a href="#许可证"><img src="https://img.shields.io/badge/License-MIT-brightgreen" alt="License"/></a>
</p>

---

## 摘要

用户体验（UX）以可用性、感知一致性与功能清晰度为核心，是真实世界用户界面（UI）的根本。
尽管多模态大语言模型（MLLM）已在视觉元素定位、GUI 智能体、设计到代码生成等 UI 任务上取得
进展，但其从界面截图中**推理** UX 的能力仍鲜有研究：UX 缺陷往往源于设计惯例与用户心智模型
之间的错位，而非可见的布局错误。为此，我们提出**首个面向 UX 缺陷诊断的视觉语言基准 UXBench**，
以及通过强化学习增强、能够进行细粒度、以体验为中心推理的多模态模型 **UI-UX**。UI-UX 在 UXBench
上取得 **79.63%** 的准确率——在论文发表时超过当时的 Claude-4.5-Sonnet（65.50%），并在约半年后
仍领先最新的 Claude-Opus-4.8（72.90%）——同时保持了良好的跨任务泛化能力与较低的推理延迟。

## 目录

- [UI-\* 系列](#ui-系列)
- [亮点](#亮点)
- [UXBench 基准](#uxbench-基准)
- [实验结果](#实验结果)
- [方法](#方法)
- [快速开始](#快速开始)
- [仓库结构](#仓库结构)
- [引用](#引用)
- [许可证](#许可证)

---

## UI-\* 系列

UI-UX 是**蚂蚁集团**面向用户界面的多模态模型系列之一：

| 项目 | 定位 | 链接 |
|------|------|------|
| **[UI-UX](https://github.com/afx-team/UI-UX)** *(本仓库)* | UX 缺陷诊断与以体验为中心的推理；提出 UXBench 基准 | [![Stars](https://img.shields.io/github/stars/afx-team/UI-UX?style=social)](https://github.com/afx-team/UI-UX) [论文](https://openaccess.thecvf.com/content/CVPR2026F/papers/Mao_Reasoning_for_Mobile_User_Experience_with_Multimodal_LLMs_Task_Benchmark_CVPRF_2026_paper.pdf) · [模型](https://huggingface.co/afx-team/UI-UX) · [Demo](https://mason111-ui-ux.hf.space/) |
| **[UI-UG](https://github.com/afx-team/UI-UG)** | 统一的 UI **理解（U**nderstanding**）与生成（G**eneration**）多模态模型：referring、grounding、captioning、generation | [![Stars](https://img.shields.io/github/stars/afx-team/UI-UG?style=social)](https://github.com/afx-team/UI-UG) [论文](https://arxiv.org/abs/2509.24361) · [仓库](https://github.com/afx-team/UI-UG) |

---

## 亮点

- **UXBench** —— 首个面向 UX 缺陷诊断的视觉语言基准：2,000 个 VQA 样本，覆盖 8 类任务、
  3 个维度（可用性、效率、可信度）。
- **8 类细粒度诊断任务** —— 每个任务都要求因果推理而非关键词匹配；标注经由 4 位资深 UX 专家
  两轮校验。
- **任务自适应奖励路由 + 非对称转移奖励** —— 基于 GRPO 的强化学习，在增强 UX 推理能力的同时
  抑制过度思考、降低推理延迟。
- **领先的实验结果** —— UI-UX 在 UXBench 上达到 **79.63%**，超过 Claude-4.5-Sonnet（65.50%），
  并持续领先最新一代前沿 MLLM。

<p align="center">
  <img src="assets/fig1_ui-ux-task-design-zh.png" width="90%" alt="UXBench 8 Tasks"/>
  <br/><em>图 1. UXBench 覆盖 3 个维度下的 8 类 UX 缺陷诊断任务。</em>
</p>

---

## UXBench 基准

UXBench 是首个面向 UX 缺陷诊断的视觉语言基准，包含从**真实移动端界面截图**构建的
**2,000 个 VQA 样本**，组织为 **3 个维度**下的 **8 类任务**。每个样本均为二选一或三选一问题，
要求将视觉证据映射到设计原则进行因果推理，而非关键词匹配。标注通过大规模 MLLM 辅助生成，
并经过**由 4 位资深 UX 专家进行的两轮校验**，以保证标签一致性。

| 维度 | 任务 | 诊断的缺陷 |
|------|------|-----------|
| **可用性 Usability** | `BubbleOcclT` | 浮层遮挡页面文本 |
| **可用性 Usability** | `BubbleOcclBtn` | 浮层遮挡可点击元素 |
| **效率 Efficiency** | `PopupNoClose` | 弹窗缺少明确的关闭控件 |
| **效率 Efficiency** | `PopupBlock` | 弹窗遮挡原生 / 小程序关闭按钮 |
| **效率 Efficiency** | `PopupStack` | 多个模态弹窗同时出现 |
| **可信度 Trustworthiness** | `MismatchBadge` | 角标内容与落地页不一致 |
| **可信度 Trustworthiness** | `MismatchContent` | 服务名称与页面文本不一致 |
| **可信度 Trustworthiness** | `MismatchFunc` | 广告描述与实际功能不一致 |

> 每个任务以 `$\boxed{X}$` 格式输出单个字母选项，便于确定性的精确匹配评分。

---

## 实验结果

UI-UX 仅以 **4B** 参数便在 UXBench 上取得最高准确率，超越了指令微调模型与推理模型——
包括规模大两个数量级（235B）的模型以及领先的闭源系统。值得注意的是，UI-UX 将其**同等规模**的
基座模型 Qwen3-VL-Thinking（4B）从 0.5254 提升至 **0.7963**，提升超过 27 个百分点，这归功于
本文提出的强化学习框架。

<p align="center">
  <img src="assets/Benchmark.png" width="90%" alt="Performance comparison on UXBench"/>
  <br/><em>图 2. 各模型在 UXBench 上的准确率对比（2,000 样本，8 类任务）。</em>
</p>

> 论文中报告 UI-UX 达到 79.63%，超过 Claude-4.5-Sonnet（65.50%）。标注 **†** 的为论文发表后
> （2026 年）补充评测的模型；UI-UX 仍领先于最新前沿模型，包括 Claude-Opus-4.8（0.7290）。

---

## 方法

UI-UX 是一个基于强化学习的增强框架，使用 **GRPO** 算法对多模态基座模型进行端到端微调，
无需人工偏好标注。其 UX 推理能力由两个机制驱动：**任务自适应奖励路由**，按任务类型选择合适的
奖励信号；以及**非对称转移奖励**，抑制冗余推理以降低延迟。

<p align="center">
  <img src="https://mdn.alipayobjects.com/huamei_hsannk/afts/img/A*riYUSKEmFPUAAAAAgBAAAAgAeud_AQ/fmt.webp" width="85%" alt="Training Pipeline"/>
  <br/><em>图 3. 训练流程：数据采集 → 标注 → 精选训练集 → 采用任务自适应奖励路由与非对称转移奖励的 GRPO 训练。</em>
</p>

| 组成 | 细节 |
|------|------|
| **基座模型** | Qwen3-VL-4B-Thinking（论文）；本次发布将基座升级为 **Qwen3.5-4B** |
| **优化方法** | GRPO（SAPO loss）+ 任务自适应奖励路由 |
| **奖励设计** | 准确率 / ROUGE-L / 定位奖励 + 非对称转移奖励 |
| **参数量** | 4B |
| **上下文长度** | 16K tokens |
| **推理方式** | 通过 `<think>...</think>` 进行思维链推理，并以奖励抑制过度思考 |

完整的训练配置与奖励函数实现见 [`cookbook/`](./cookbook/)。

---

## 快速开始

### 安装

```bash
pip install -r requirements.txt
```

### 使用 Transformers 推理

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model = AutoModelForImageTextToText.from_pretrained(
    "afx-team/UI-UX", dtype="auto", device_map="auto"
)
processor = AutoProcessor.from_pretrained("afx-team/UI-UX")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "screenshot.png"},
            {"type": "text", "text": """Core Task: Evaluate whether the 'pop-up' offers users an explicit control for closing it.
Options:
A. No modal pop-up is present
B. The modal pop-up lacks an explicit close control
C. The modal pop-up has an explicit close control
Output Format: $\\boxed{X}$ (where X is one of A-C)."""},
        ],
    }
]

inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt"
).to(model.device)

output = model.generate(**inputs, max_new_tokens=8192)
response = processor.decode(output[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
print(response)
```

### 使用 vLLM 推理（推荐）

```bash
vllm serve afx-team/UI-UX --port 8000 --max-model-len 16384 \
    --dtype bfloat16 --enable-reasoning --reasoning-parser deepseek_r1
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")
response = client.chat.completions.create(
    model="afx-team/UI-UX",
    messages=[{"role": "user", "content": [...]}],
    max_tokens=8192
)
print(response.choices[0].message.content)
```

更多完整示例（含 UXBench 批量评测）见 [`cookbook/`](./cookbook/)。

---

## 仓库结构

```
UI-UX/
├── assets/                 # Logo、图表
├── cookbook/               # 使用示例
│   ├── inference_transformers.py
│   ├── inference_vllm.py
│   ├── eval_uxbench.py
│   ├── serve_vllm.sh
│   └── README.md
├── .github/                # Issue / PR 模板
├── app.py                  # Gradio demo
├── README.md
├── requirements.txt
├── LEGAL.md
└── LICENSE
```

---

## 引用

如果 UXBench 或 UI-UX 对你的研究有帮助，请引用：

```bibtex
@inproceedings{uiux2026,
  title={Reasoning for Mobile User Experience with Multimodal LLMs: Task, Benchmark, and Approach},
  author={Mao, Ruichao and Fang, Zhou and Guo, Teng and Yang, Hao and Li, Yaping and Peng, Shaohua and Huang, Maji and Lin, Xiaoyu and Liu, Shuoyang and Li, Xuepeng and Zhang, Yuyu and Rao, Hai},
  booktitle={CVPR Findings},
  year={2026}
}
```

---

## 许可证

本项目基于 [MIT License](./LICENSE) 发布。关于模型与基准的附加条款，请参阅
[`LEGAL.md`](./LEGAL.md)。

---

## 致谢

UI-UX 基于 [Qwen3-VL](https://github.com/QwenLM/Qwen2.5-VL) 构建，并使用
[ms-swift](https://github.com/modelscope/ms-swift) 训练。感谢开源社区提供的这些基础工作。
