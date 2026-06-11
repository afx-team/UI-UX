# UI-UX Cookbook

Quick-start examples for inference, evaluation, and training.

## Installation

```bash
pip install transformers>=4.51.0 torch>=2.0.0 accelerate

# For vLLM deployment
pip install vllm>=0.9.0 openai

# For training with ms-swift
pip install ms-swift[llm] math-verify rouge-score latex2sympy2-extended
```

## Inference

### 1. Transformers

```python
from inference_transformers import load_uiux_model, predict_ux_issue
from PIL import Image

model, processor = load_uiux_model("UI-UX/UI-UX-4B")
image = Image.open("screenshot.png")
result = predict_ux_issue(model, processor, image, task="PopupNoClose")
print(result['answer'])  # e.g., "C"
```

### 2. vLLM (Recommended)

```bash
bash serve_vllm.sh UI-UX/UI-UX-4B 8000
```

```python
from inference_vllm import predict_ux_issue_vllm

result = predict_ux_issue_vllm("screenshot.png", task="PopupNoClose")
print(result['answer'])
```

### 3. UXBench Evaluation

```bash
python eval_uxbench.py \
    --model_path UI-UX/UI-UX-4B \
    --data_dir ./UXBench \
    --output_dir ./results
```

---

## Training with ms-swift

UI-UX is trained using [ms-swift](https://github.com/modelscope/ms-swift) with a two-stage pipeline:

### Overview

| Stage | Method | Purpose |
|-------|--------|---------|
| Stage 1 | SFT (LoRA) | Warm-start on curated UX diagnosis examples |
| Stage 2 | GRPO | Reinforce correct reasoning with custom reward |

### Key Training Details

- **Base model**: `Qwen/Qwen3.5-4B`
- **LoRA config**: rank=32, alpha=32 (SFT) / alpha=128 (GRPO)
- **Modules**: all-linear (ViT frozen, aligner frozen in GRPO)
- **GRPO variant**: SAPO loss with asymmetric temperature (tau_pos=1.0, tau_neg=1.15)
- **Reward functions**: `HybridRewardv2` (accuracy) + `LengthReward` (reasoning length) + `repetition` (penalize loops)
- **Sampling**: 8 generations per prompt, temperature=1.0, top_k=80
- **Hardware**: 8×A100 80GB, DeepSpeed ZeRO-2

### Quick Start

```bash
# Edit dataset paths in train_swift.sh, then:
bash train_swift.sh
```

### Stage 1: SFT

```bash
NPROC_PER_NODE=8 swift sft \
    --model Qwen/Qwen3.5-4B \
    --dataset 'path/to/sft_data.jsonl' \
    --tuner_type lora \
    --lora_rank 32 --lora_alpha 32 \
    --target_modules all-linear \
    --freeze_vit true \
    --torch_dtype bfloat16 \
    --attn_impl flash_attn \
    --max_length 16384 \
    --num_train_epochs 3 \
    --learning_rate 1e-4 \
    --deepspeed zero2 \
    --output_dir ./output/sft
```

**SFT Data Format** (JSONL, OpenAI chat format):

```json
{
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image", "image": "base64://..."},
        {"type": "text", "text": "Core Task: Evaluate whether the pop-up offers...\nOptions:\nA. ...\nB. ...\nC. ...\nOutput Format: $\\boxed{X}$"}
      ]
    },
    {
      "role": "assistant",
      "content": "<think>\nAnalyzing the screenshot...\n</think>\n\n$\\boxed{C}$"
    }
  ]
}
```

### Stage 2: GRPO

```bash
NPROC_PER_NODE=8 swift rlhf \
    --model Qwen/Qwen3.5-4B \
    --adapters ./output/sft/checkpoint-best \
    --ref_adapters ./output/sft/checkpoint-best \
    --dataset 'path/to/grpo_data.parquet' \
    --rlhf_type grpo \
    --loss_type sapo \
    --tau_pos 1.0 --tau_neg 1.15 \
    --external_plugins reward_plugin.py \
    --reward_funcs external_hybridv2 external_length repetition \
    --lora_rank 32 --lora_alpha 128 \
    --freeze_vit true --freeze_aligner true \
    --max_completion_length 4096 \
    --num_generations 8 \
    --temperature 1.0 --top_k 80 \
    --use_vllm true --vllm_mode colocate \
    --vllm_tensor_parallel_size 4 \
    --learning_rate 5e-6 \
    --deepspeed zero2 \
    --output_dir ./output/grpo
```

**GRPO Data Format** (Parquet with columns `messages` and `solution`):

| Column | Type | Description |
|--------|------|-------------|
| `messages` | list[dict] | User message with image + task prompt (no assistant turn) |
| `solution` | str | Ground truth answer, e.g. `$\boxed{C}$` |

### Custom Reward Functions

See [`reward_plugin.py`](./reward_plugin.py) for the full implementation:

- **`external_hybridv2`**: Auto-routes reward computation based on solution format (latex → math verify, coordinates → IoU, JSON → key matching, else → ROUGE-L)
- **`external_length`**: Cosine-shaped reward encouraging reasoning tokens in [256, 1024] range
- **`repetition`** (built-in): Penalizes repetitive generation

### Training Tips

1. **SFT first**: Always warm-start with SFT before GRPO. Cold-start GRPO on VLMs converges poorly.
2. **Overlong filter**: Set `--overlong_filter true` to skip samples where all generations exceed `max_completion_length`.
3. **Dynamic sampling**: `--dynamic_sample true --max_resample_times 3` resamples when all generations are correct/wrong (no gradient signal).
4. **Image resolution**: Set `IMAGE_MAX_TOKEN_NUM=1024` environment variable to cap visual token count during GRPO (saves memory).
5. **LoRA alpha**: Use higher alpha (128) in GRPO than SFT (32) to allow larger policy updates.

---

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

- **Base**: Qwen3.5-4B (paper: Qwen3-VL-4B-Thinking; this release upgrades base)
- **Fine-tuning**: GRPO with Asymmetric Transition Reward (SAPO)
- **Parameters**: 4B
- **Context Length**: 16K
- **UXBench Score**: 79.63%
