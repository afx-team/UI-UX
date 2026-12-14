"""
UI-UX Inference with vLLM (Recommended for Production)

Compatible with Qwen3-VL API.
"""

import os
import base64
from openai import OpenAI
from PIL import Image


def encode_image(image_path):
    """Encode image to base64 string."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def predict_ux_issue_vllm(
    image,
    task="PopupNoClose",
    api_url="http://localhost:8000/v1",
    model_name="UI-UX/UI-UX-4B",
    api_key="dummy"
):
    """
    Predict UX issue using vLLM API.

    Args:
        image: PIL Image, image path, or base64 encoded string
        task: UX task name
        api_url: vLLM server URL
        model_name: Model name
        api_key: API key

    Returns:
        Dictionary with answer and reasoning
    """
    # Handle image input
    if isinstance(image, str):
        if os.path.exists(image):
            image_base64 = encode_image(image)
        else:
            # Assume already base64 encoded
            image_base64 = image
    else:
        # PIL Image
        import io
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        image_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

    # Task prompts (same as transformers version)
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

    # Create client
    client = OpenAI(base_url=api_url, api_key=api_key)

    # Make API call
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_base64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ],
        max_tokens=8192,
        temperature=0.7,
        top_p=0.9
    )

    content = response.choices[0].message.content

    # Extract answer
    import re
    match = re.search(r'\\boxed{([A-C])}', content)
    answer = match.group(1) if match else None

    return {
        "answer": answer,
        "full_response": content
    }


if __name__ == "__main__":
    # Example usage
    # Make sure vLLM server is running:
    # vllm serve UI-UX/UI-UX-4B --port 8000 --max-model-len 16384

    result = predict_ux_issue_vllm(
        "example_screenshot.png",
        task="PopupNoClose",
        api_url="http://localhost:8000/v1"
    )
    print(f"Answer: {result['answer']}")
    print(f"Reasoning: {result['full_response']}")
