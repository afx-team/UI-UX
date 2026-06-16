---
title: UI-UX UX Defect Diagnosis
emoji: 🤗
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "5.29.0"
app_file: app.py
pinned: false
license: mit
hardware: zero-a10g
---

<h1 align="center">
  <img src="assets/logo.svg" width="60" alt="UI-UX Logo"/>
  UI-UX
</h1>
<h3 align="center">Reasoning for Mobile User Experience with Multimodal LLMs: Task, Benchmark, and Approach</h3>

<p align="center">
  <a href="https://cvpr.thecvf.com/virtual/2026/poster/41386"><img src="https://img.shields.io/badge/CVPR%202026-Findings-blue" alt="CVPR 2026 Findings"/></a>
  <a href="https://openaccess.thecvf.com/content/CVPR2026F/papers/Mao_Reasoning_for_Mobile_User_Experience_with_Multimodal_LLMs_Task_Benchmark_CVPRF_2026_paper.pdf"><img src="https://img.shields.io/badge/Paper-PDF-red" alt="Paper"/></a>
  <a href="https://huggingface.co/afx-team/UI-UX"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-UI--UX-yellow" alt="Model"/></a>
  <a href="https://mason111-ui-ux.hf.space/"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Space-Demo-orange" alt="Demo"/></a>
  <a href="#license"><img src="https://img.shields.io/badge/License-MIT-brightgreen" alt="License"/></a>
</p>

<p align="center">
  <b>UI-UX</b> is a multimodal LLM optimized for UI/UX defect diagnosis.<br/>
  Built on Qwen3.5 + task-aware GRPO reinforcement learning,<br/>
  it achieves <b>79.63%</b> on UXBench — surpassing Claude-4.5-Sonnet (65.50%) and GPT-4o class models.
</p>

---

## Highlights

- **State-of-the-art UX reasoning** — 79.63% on UXBench
- **UXBench** — first vision-language benchmark for UX defect diagnosis, 2000 samples across 8 tasks
- **8 diagnostic tasks** covering Usability, Efficiency, and Trustworthiness
- **Thinking mode** — chain-of-thought reasoning via `<think>...</think>` tokens, with reward-based mitigation of overthinking

<p align="center">
  <img src="assets/fig1_tasks.jpeg" width="90%" alt="UXBench 8 Tasks"/>
  <br/><em>UXBench: 8 UX defect diagnosis tasks across 3 dimensions</em>
</p>

---

## Performance

<p align="center">
  <img src="assets/Benchmark.png" width="90%" alt="Performance comparison on UXBench"/>
  <br/><em>Performance comparison of different models on UXBench (2,000 samples, 8 tasks)</em>
</p>

---

## Architecture

<p align="center">
  <img src="assets/fig3_pipeline.png" width="85%" alt="Training Pipeline"/>
  <br/><em>Training pipeline: Raw Data Collection → Label → Final Train Datasets → GRPO with Asymmetric Transition Reward</em>
</p>

- **Base model**: Qwen3.5 (paper used Qwen3-VL-Thinking; this release upgrades to Qwen3.5)
- **Training**: GRPO with Asymmetric Transition Reward
- **Data**: Multi-task UX datasets (BubbleBtn, BubbleNum, MiniPgm, ModelClose, MultiModel, TextCon, TextOcc, MarkerCons)
- **Context length**: 16K tokens

---

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Inference with Transformers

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

### Inference with vLLM (Recommended)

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

See [`cookbook/`](./cookbook/) for complete examples including batch evaluation on UXBench.

---

## UXBench Benchmark

UXBench is the first vision-language benchmark for UX defect diagnosis, containing **2,000** VQA samples across **8 tasks** in **3 dimensions**:

| Dimension | Tasks | Description |
|-----------|-------|-------------|
| **Usability** | BubbleOcclT, BubbleOcclBtn, PopupNoClose | Text/button occlusion, missing close controls |
| **Efficiency** | PopupBlock, PopupStack | Popup blocking interactions, dialog stacking |
| **Trustworthiness** | MismatchBadge, MismatchContent, MismatchFunc | Inconsistencies in badges, content, and ads |


---

## Repository Structure

```
UI-UX/
├── assets/                # Logo, figures
├── cookbook/               # Usage examples
│   ├── inference_transformers.py
│   ├── inference_vllm.py
│   ├── eval_uxbench.py
│   ├── serve_vllm.sh
│   └── README.md
├── .github/               # Issue/PR templates
├── app.py                 # Gradio demo
├── README.md
├── requirements.txt
├── LEGAL.md
└── LICENSE             
```

---

## Citation

```bibtex
@inproceedings{uiux2026,
  title={Reasoning for Mobile User Experience with Multimodal LLMs: Task, Benchmark, and Approach},
  author={Mao, Ruichao and Fang, Zhou and Guo, Teng and Yang, Hao and Li, Yaping and Peng, Shaohua and Huang, Maji and Lin, Xiaoyu and Liu, Shuoyang and Li, Xuepeng and Zhang, Yuyu and Rao, Hai},
  booktitle={CVPR Findings},
  year={2026}
}
```

---

## License

This project is licensed under the [MIT License](./LICENSE).

---

## Acknowledgements

UI-UX is built upon [Qwen3.5-VL](https://github.com/QwenLM/Qwen2.5-VL) and trained with [ms-swift](https://github.com/modelscope/ms-swift).
