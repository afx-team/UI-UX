# UI-UX Cookbook

Quick start examples for UI-UX model inference.

## Installation

```bash
pip install transformers>=4.51.0 torch>=2.0.0 accelerate

# For vLLM deployment
pip install vllm>=0.9.0 openai
```

## Quick Start

### 1. Transformers Inference

```python
from inference_transformers import load_uiux_model, predict_ux_issue
from PIL import Image

# Load model
model, processor = load_uiux_model("UI-UX/UI-UX-4B")

# Load UI screenshot
image = Image.open("screenshot.png")

# Predict UX issue
result = predict_ux_issue(model, processor, image, task="PopupNoClose")
print(result['answer'])  # Output: C
```

Or use the model directly with standard transformers API:

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model = AutoModelForImageTextToText.from_pretrained(
    "UI-UX/UI-UX-4B",
    dtype="auto",
    device_map="auto"
)
processor = AutoProcessor.from_pretrained("UI-UX/UI-UX-4B")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "screenshot.png"},
            {"type": "text", "text": "Describe the UX issues in this UI."}
        ]
    }
]

inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
)
inputs = inputs.to(model.device)

output = model.generate(**inputs, max_new_tokens=512)
output_trimmed = output[0][len(inputs.input_ids[0]):]
response = processor.decode(output_trimmed, skip_special_tokens=True)
print(response)
```

### 2. vLLM Deployment (Recommended)

Start server:
```bash
# Single GPU
bash serve_vllm.sh UI-UX/UI-UX-4B 8000

# Multi-GPU (e.g., 4 GPUs)
vllm serve UI-UX/UI-UX-4B --tensor-parallel-size 4 --port 8000
```

Client code:
```python
from inference_vllm import predict_ux_issue_vllm

result = predict_ux_issue_vllm(
    "screenshot.png",
    task="PopupNoClose",
    api_url="http://localhost:8000/v1"
)
print(result['answer'])
```

### 3. UXBench Evaluation

```bash
python eval_uxbench.py \
    --model_path UI-UX/UI-UX-4B \
    --data_dir ./UXBench \
    --output_dir ./results
```

## Supported Tasks

| Task | Description |
|------|-------------|
| `BubbleOcclT` | Text overlay occluding page text |
| `BubbleOcclBtn` | Text overlay occluding buttons |
| `PopupNoClose` | Modal popup without close control |
| `PopupBlock` | Popup blocking mini-program close button |
| `PopupStack` | Multiple modal dialogs |
| `MismatchBadge` | Inconsistent badge and functionality |
| `MismatchContent` | Inconsistent service description |
| `MismatchFunc` | Inconsistent ad and landing page |

## Model Architecture

- **Base**: Qwen3-VL-4B-Thinking
- **Fine-tuning**: GRPO with Asymmetric Transition Reward
- **Parameters**: 4B
- **Context Length**: 16K
- **UXBench Score**: 79.63%
