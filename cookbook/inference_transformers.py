"""
UI-UX Inference with Transformers

Compatible with Qwen3-VL API.
Base model: Qwen3-VL-4B-Thinking + LoRA weights
"""

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image


def load_uiux_model(model_path="UI-UX/UI-UX-4B", dtype="auto", device="auto", attn_impl=None):
    """
    Load UI-UX model.

    Args:
        model_path: HuggingFace model name or local path
        dtype: Data type ("auto", "bfloat16", "float16", etc.)
        device: Device to load model on
        attn_impl: Attention implementation (None or "flash_attention_2")

    Returns:
        model, processor tuple
    """
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    # Default dtype handling
    if dtype == "auto":
        dtype = torch.bfloat16

    # Build kwargs
    kwargs = {
        "pretrained_model_name_or_path": model_path,
        "dtype": dtype,
        "device_map": device,
        "trust_remote_code": True
    }
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl

    model = AutoModelForImageTextToText.from_pretrained(**kwargs)

    return model, processor


def predict_ux_issue(model, processor, image, task="PopupNoClose", max_tokens=8192,
                     temperature=0.7, top_p=0.9):
    """
    Predict UX issue from UI screenshot.

    Args:
        model: Loaded model
        processor: Processor
        image: PIL Image, image path, or URL
        task: UX task name
        max_tokens: Max generation tokens
        temperature: Sampling temperature
        top_p: Nucleus sampling parameter

    Returns:
        Dictionary with answer and reasoning
    """

    # Task prompts
    TASK_PROMPTS = {
        "BubbleOcclT": """Core Task: Based solely on the provided single UI screenshot, determine whether the 'non-blocking text overlay that requires a close button' obscures the text on the current page.
Options:
A. The screenshot does not contain a 'non-blocking text overlay' that requires a close button.
B. Such an overlay exists but does not obscure the page text.
C. Such an overlay exists and obscures the page text.
Output Format: Please analyze the provided UI screenshot, and output your evaluation result in the format $\\boxed{X}$ (where X is one of A-C).""",

        "BubbleOcclBtn": """Core Task: Based solely on the provided single UI screenshot, determine whether the 'non-blocking text overlay that requires a close button' obscures the clickable hot-zone elements on the current page.
Options:
A. The screenshot does not contain a 'non-blocking text overlay' that requires a close button.
B. Such an overlay exists but does not obscure clickable elements.
C. Such an overlay exists and obscures clickable elements.
Output Format: Please analyze the screenshot, and output result in the format $\\boxed{X}$ (where X is one of A-C).""",

        "PopupNoClose": """Core Task: Evaluate, based solely on the provided single UI screenshot, whether the 'pop-up' within it offers users an explicit control for closing it.
Options:
A. No modal pop-up is present
B. The modal pop-up lacks an explicit close control
C. The modal pop-up has an explicit close control
Output Format: Please analyze the provided UI screenshot, and output your evaluation result in the format $\\boxed{X}$ (where X is one of A-C).""",

        "PopupBlock": """Core Task: Based solely on the provided single UI screenshot, determine if the screenshot originates from a mini-program. If the screenshot is from a mini-program, determine whether the 'pop-up' window within its interface causes the mini-program framework's native 'Close button in the upper-right corner' to become unclickable.
Options:
A. Not a mini-program screenshot.
B. Clickable.
C. Not clickable.
Output Format: Please analyze the screenshot, and output result in the format $\\boxed{X}$ (where X is one of A-C).""",

        "PopupStack": """Core Task: Based solely on the provided single UI screenshot, determine whether the current interface contains two or more modal dialogs simultaneously.
Options:
A. Yes
B. No
Output Format: Please analyze the provided UI screenshot, and output your evaluation result in the format $\\boxed{X}$ (where X is one of A-B).""",

        "MismatchBadge": """Core Task: Evaluate whether there is an "inconsistency between the badge and functionality" issue.
Options:
A. Inconsistent
B. Consistent
Output Format: Please analyze the screenshot, and output result in the format $\\boxed{X}$ (where X is one of A-B).""",

        "MismatchContent": """Core Task: The service description must match the overall functionality of the service page screenshot.
Options:
A. Inconsistent
B. Consistent
Output Format: Please analyze the screenshot, and output result in the format $\\boxed{X}$ (where X is one of A-B).""",

        "MismatchFunc": """Core Task: Based on the Landing Page Screenshot and Placement Information, determine whether there is an "inconsistency between the advertisement and the landing page" issue.
Options:
A. Inconsistency Between Advertisement and Landing Page
B. Consistency Between Advertisement and Landing Page
Output Format: Please analyze the screenshot, and output result in the format $\\boxed{X}$ (where X is one of A-B).""",
    }

    prompt = TASK_PROMPTS.get(task, TASK_PROMPTS["PopupNoClose"])

    # Build messages
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
            ]
        }
    ]

    # Process inputs
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    inputs = inputs.to(model.device)

    # Generate
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True
        )

    # Decode output (trim input tokens)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    response = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]

    # Extract answer from boxed format
    import re
    match = re.search(r'\\boxed{([A-C])}', response)
    answer = match.group(1) if match else None

    return {
        "answer": answer,
        "full_response": response
    }


if __name__ == "__main__":
    # Example usage
    model, processor = load_uiux_model("UI-UX/UI-UX-4B")

    # Example 1: Local image file
    # image = Image.open("example_screenshot.png")
    # result = predict_ux_issue(model, processor, image, task="PopupNoClose")

    # Example 2: Image URL
    image_url = "https://example.com/ui_screenshot.png"
    result = predict_ux_issue(model, processor, image_url, task="PopupNoClose")

    print(f"Answer: {result['answer']}")
    print(f"Reasoning: {result['full_response']}")
