# UI-UX: User Experience Reasoning with Multimodal LLMs

[![CVPR 2026 Findings](https://img.shields.io/badge/CVPR%202026-Findings-blue)](https://cvpr.thecvf.com/)
[![Paper](https://img.shields.io/badge/Paper-PDF-red)](./UI-UX.pdf)
[![Model](https://img.shields.io/badge/🤗%20Model-UI--UX%2FUI--UX--4B-yellow)](https://huggingface.co/UI-UX/UI-UX-4B)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-UI--UX%2FUXBench-green)](https://huggingface.co/datasets/UI-UX/UXBench)

**UI-UX** is a 4B parameter multimodal large language model (MLLM) specifically optimized for UI/UX defect diagnosis. Built upon Qwen3-VL-4B-Thinking and enhanced via task-aware reinforcement learning, UI-UX achieves state-of-the-art performance on UXBench.

## 🏆 Key Results

| Model | Params | UXBench Avg. |
|-------|--------|--------------|
| **UI-UX (Ours)** | **4B** | **79.63%** |
| Claude-4.5-Sonnet | - | 65.50% |
| Qwen3-VL-Thinking | 235B | 58.54% |
| Qwen3-VL | 235B | 56.00% |

## 📋 UXBench

UXBench is the first vision-language benchmark for UX defect diagnosis, containing **2,000** VQA samples across **8 tasks** in **3 dimensions**:

- **Usability**: BubbleOcclT, BubbleOcclBtn, PopupNoClose
- **Efficiency**: PopupBlock, PopupStack
- **Trustworthiness**: MismatchBadge, MismatchContent, MismatchFunc

## 🚀 Quick Start

### Installation

```bash
pip install transformers>=4.51.0 torch>=2.0.0 accelerate
```

### Inference with Transformers

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

# default: Load the model on the available device(s)
model = AutoModelForImageTextToText.from_pretrained(
    "UI-UX/UI-UX-4B", dtype="auto", device_map="auto"
)

# We recommend enabling flash_attention_2 for better acceleration and memory saving, especially in multi-image and video scenarios.
# model = AutoModelForImageTextToText.from_pretrained(
#     "UI-UX/UI-UX-4B",
#     dtype=torch.bfloat16,
#     attn_implementation="flash_attention_2",
#     device_map="auto",
# )

processor = AutoProcessor.from_pretrained("UI-UX/UI-UX-4B")

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": "https://example.com/ui_screenshot.png",
            },
            {"type": "text", "text": """Core Task: Evaluate, based solely on the provided single UI screenshot, whether the 'pop-up' within it offers users an explicit control for closing it.
Options:
A. No modal pop-up is present
B. The modal pop-up lacks an explicit close control
C. The modal pop-up has an explicit close control
Output Format: Please analyze the provided UI screenshot, and output your evaluation result in the format $\boxed{X}$ (where X is one of A-C)."""},
        ],
    }
]

# Preparation for inference
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
)
inputs = inputs.to(model.device)

# Inference: Generation of the output
generated_ids = model.generate(**inputs, max_new_tokens=128)
generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)
print(output_text)  # ["$\\boxed{C}$ The modal popup has an explicit close control."]
```

### Inference with vLLM (Recommended)

```bash
# Start server
vllm serve UI-UX/UI-UX-4B --port 8000 --max-model-len 16384

# Or use provided script
bash cookbook/serve_vllm.sh UI-UX/UI-UX-4B 8000
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")

response = client.chat.completions.create(
    model="UI-UX/UI-UX-4B",
    messages=[{"role": "user", "content": [...]}],
    max_tokens=512
)
print(response.choices[0].message.content)
```

## 📁 Repository Structure

```
UI-UX/
├── cookbook/               # Usage examples
│   ├── inference_transformers.py  # Transformers API
│   ├── inference_vllm.py          # vLLM API
│   ├── eval_uxbench.py            # UXBench eval
│   ├── serve_vllm.sh              # Start vLLM server
│   └── README.md
├── README.md
├── requirements.txt
└── UI-UX.pdf              # Paper PDF
```

## 📚 Citation

```bibtex
@inproceedings{uiux2026,
  title={Reasoning for Mobile User Experience with Multimodal LLMs: Task, Benchmark, and Approach},
  author={Anonymous},
  booktitle={CVPR Findings},
  year={2026}
}
```

## 📄 License

MIT License
