"""
UXBench Evaluation Script

Evaluate UI-UX model on UXBench benchmark.
"""

import os
import json
import argparse
from tqdm import tqdm
from collections import defaultdict
import re

# Import inference functions
from inference_transformers import load_uiux_model, predict_ux_issue


def load_uxbench(data_dir, split="test"):
    """Load UXBench dataset."""
    json_path = os.path.join(data_dir, f"{split}.json")

    if not os.path.exists(json_path):
        raise FileNotFoundError(
            f"UXBench data not found at {json_path}. "
            "Please download from https://huggingface.co/datasets/UI-UX/UXBench"
        )

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    return data


def extract_answer(text):
    """Extract answer from boxed format."""
    match = re.search(r'\\boxed{([A-C])}', text)
    if match:
        return match.group(1)
    # Try alternative patterns
    match = re.search(r'\$\\boxed{([A-C])}\$', text)
    if match:
        return match.group(1)
    return None


def evaluate(model, processor, dataset, output_dir):
    """Evaluate model on UXBench."""

    results = []
    task_correct = defaultdict(int)
    task_total = defaultdict(int)

    for item in tqdm(dataset, desc="Evaluating"):
        image_path = os.path.join(os.path.dirname(output_dir), item['image'])
        task = item['task']
        ground_truth = item['answer']

        # Predict
        result = predict_ux_issue(model, processor, image_path, task=task)
        predicted = result['answer']

        # Record result
        results.append({
            'sample_id': item.get('id', ''),
            'task': task,
            'question': item['question'],
            'ground_truth': ground_truth,
            'prediction': predicted,
            'raw_output': result['full_response'],
            'correct': predicted == ground_truth
        })

        # Update metrics
        task_total[task] += 1
        if predicted == ground_truth:
            task_correct[task] += 1

    # Compute per-task accuracy
    task_accuracies = {
        task: task_correct[task] / task_total[task]
        for task in task_total.keys()
    }

    # Overall accuracy
    total_correct = sum(task_correct.values())
    total = sum(task_total.values())
    overall_accuracy = total_correct / total if total > 0 else 0.0

    # Print results
    print("\n" + "=" * 60)
    print("UXBench Evaluation Results")
    print("=" * 60)

    task_groups = {
        "Usability": ["BubbleOcclT", "BubbleOcclBtn", "PopupNoClose"],
        "Efficiency": ["PopupBlock", "PopupStack"],
        "Trustworthiness": ["MismatchBadge", "MismatchContent", "MismatchFunc"]
    }

    for group, tasks in task_groups.items():
        print(f"\n{group}:")
        for task in tasks:
            acc = task_accuracies.get(task, 0.0)
            correct = task_correct[task]
            total = task_total[task]
            print(f"  {task:20s}: {acc:.4f} ({correct}/{total})")

    print("\n" + "=" * 60)
    print(f"Overall Accuracy: {overall_accuracy:.4f} ({total_correct}/{total})")
    print("=" * 60)

    # Save results
    os.makedirs(output_dir, exist_ok=True)

    output_file = os.path.join(output_dir, "results.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'overall_accuracy': overall_accuracy,
            'task_accuracies': task_accuracies,
            'task_correct': dict(task_correct),
            'task_total': dict(task_total),
            'samples': results
        }, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {output_file}")

    return overall_accuracy


def main():
    parser = argparse.ArgumentParser(description="Evaluate UI-UX on UXBench")
    parser.add_argument("--model_path", type=str, default="UI-UX/UI-UX-4B",
                        help="Path to UI-UX model")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to UXBench dataset directory")
    parser.add_argument("--output_dir", type=str, default="./results",
                        help="Output directory for results")
    parser.add_argument("--split", type=str, default="test",
                        help="Dataset split to evaluate")

    args = parser.parse_args()

    # Load model
    print(f"Loading model from {args.model_path}...")
    model, processor = load_uiux_model(args.model_path)

    # Load dataset
    print(f"Loading UXBench {args.split} split...")
    dataset = load_uxbench(args.data_dir, args.split)
    print(f"Loaded {len(dataset)} samples")

    # Evaluate
    evaluate(model, processor, dataset, args.output_dir)


if __name__ == "__main__":
    main()
