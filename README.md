<p align="center">
  <img src="assets/logo.svg" width="120" alt="UI-UX Logo"/>
</p>

<h1 align="center">UI-UX</h1>
<h3 align="center">User Experience Reasoning with Multimodal LLMs</h3>

<p align="center">
  <a href="https://cvpr.thecvf.com/"><img src="https://img.shields.io/badge/CVPR%202026-Findings-blue" alt="CVPR 2026 Findings"/></a>
  <a href="./UI-UX.pdf"><img src="https://img.shields.io/badge/Paper-PDF-red" alt="Paper"/></a>
  <a href="https://huggingface.co/afx-team/UI-UX-4B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-UI--UX--4B-yellow" alt="Model"/></a>
  <a href="https://huggingface.co/spaces/afx-team/demo"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Space-Demo-orange" alt="Demo"/></a>
  <a href="#license"><img src="https://img.shields.io/badge/License-MIT-brightgreen" alt="License"/></a>
</p>

<p align="center">
  <b>UI-UX</b> is a 4B-parameter multimodal LLM optimized for UI/UX defect diagnosis.<br/>
  Built on Qwen3.5-4B + task-aware GRPO reinforcement learning,<br/>
  it achieves <b>79.63%</b> on UXBench — surpassing Claude-4.5-Sonnet (65.50%) and GPT-4o class models.
</p>

---

## Highlights

- **State-of-the-art UX reasoning** — 79.63% on UXBench with only 4B parameters
- **8 diagnostic tasks** covering Usability, Efficiency, and Trustworthiness
- **Drop-in deployment** — compatible with Transformers and vLLM, OpenAI-compatible API
- **Thinking mode** — chain-of-thought reasoning via `<think>...</think>` tokens

<p align="center">
  <img src="assets/fig1_tasks.jpeg" width="90%" alt="UXBench 8 Tasks"/>
  <br/><em>UXBench: 8 UX defect diagnosis tasks across 3 dimensions</em>
</p>

---

## Performance

Full comparison on **UXBench** (2,000 samples, 8 tasks):

### Instruct Models

| Model | Params | BubbleOccT | BubbleOccBtn | PopupNoClose | PopupBlock | PopupStack | MismatchBadge | MismatchContent | MismatchFunc | **AVG** |
|-------|--------|-----------|-------------|-------------|-----------|-----------|--------------|----------------|-------------|---------|
| Llava3-Next | 8B | 0* | 0.10 | 0.22 | 0.22 | 0.26 | 0.19 | 0* | 0* | 0.1200 |
| Qwen2.5-VL | 72B | 0.09* | 0.51 | 0.70 | 0.55 | 0.56 | 0.69 | 0.68 | 0.71 | 0.5482 |
| Qwen3-VL | 235B | 0.30 | 0.57 | 0.79 | 0.40 | 0.52 | 0.62 | 0.64 | 0.70 | 0.5600 |
| InternVL-3 | 2B | 0.30 | 0.34 | 0.61 | 0.0 | 0.34 | 0.52 | 0.11 | 0.08 | 0.2875 |
| InternVL-3.5 | 2B | 0.42 | 0.34 | 0.43 | 0.26 | 0.37 | 0.61 | 0.72 | 0.76 | 0.4888 |
| MiniCPM-V-4.5 | 8B | 0.30 | 0.39 | 0.56 | 0.33 | 0.55 | 0.53 | 0.65 | 0.76 | 0.5086 |

### Reasoning Models

| Model | Params | BubbleOccT | BubbleOccBtn | PopupNoClose | PopupBlock | PopupStack | MismatchBadge | MismatchContent | MismatchFunc | **AVG** |
|-------|--------|-----------|-------------|-------------|-----------|-----------|--------------|----------------|-------------|---------|
| GLM-4.1-Thinking | 9B | 0* | 0.60 | 0.62 | 0.34 | 0.32 | 0.32 | 0.04* | 0.01* | 0.2813 |
| Qwen3-VL-Thinking | 4B | 0.47 | 0.49 | 0.72 | 0.39 | 0.50 | 0.52 | 0.63 | 0.65 | 0.5254 |
| Qwen3-VL-Thinking | 235B | 0.52 | 0.61 | **0.82** | 0.47 | 0.56 | 0.54 | 0.64 | 0.70 | 0.5854 |
| InternVL-3.5 | 4B | 0* | 0.39 | 0.65 | 0.38 | 0.50 | 0.59 | 0.68 | 0.72 | 0.4888 |
| MimoVL-0528 | 7B | 0.58 | 0.56 | 0.74 | 0.41 | 0.52 | 0.54 | 0.40 | 0.60 | 0.5438 |
| Claude-3.7-Sonnet | – | 0.64 | 0.66 | 0.78 | 0.56 | 0.53 | 0.61 | 0.65 | **0.76** | 0.6488 |
| Claude-4-Sonnet | – | 0.64 | 0.52 | 0.77 | 0.46 | 0.52 | 0.68 | 0.66 | 0.74 | 0.6238 |
| Claude-4.5-Sonnet | – | 0.65 | 0.55 | 0.77 | 0.53 | 0.66 | 0.70 | 0.66 | 0.72 | 0.6550 |
| **UI-UX (Ours)** | **4B** | **0.79** | **0.88** | 0.79 | **0.77** | **0.94** | **0.72** | **0.71** | **0.76** | **0.7963** |

> \* indicates format parsing failures or excessively long reasoning outputs during evaluation.

---

## Architecture

<p align="center">
  <img src="assets/fig3_pipeline.png" width="85%" alt="Training Pipeline"/>
  <br/><em>Training pipeline: Raw Data Collection → Label → Final Train Datasets → GRPO with Asymmetric Transition Reward</em>
</p>

- **Base model**: Qwen3.5-4B (paper used Qwen3-VL-4B-Thinking; this release upgrades to Qwen3.5-4B)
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
    "afx-team/UI-UX-4B", dtype="auto", device_map="auto"
)
processor = AutoProcessor.from_pretrained("afx-team/UI-UX-4B")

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
vllm serve afx-team/UI-UX-4B --port 8000 --max-model-len 16384 \
    --dtype bfloat16 --enable-reasoning --reasoning-parser deepseek_r1
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")
response = client.chat.completions.create(
    model="afx-team/UI-UX-4B",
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

Download: [huggingface.co/spaces/afx-team/demo](https://huggingface.co/spaces/afx-team/demo)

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
├── LICENSE
└── UI-UX.pdf              # Paper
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
