"""
Evaluation script for the Qwen GSM8K challenge.

Compares predictions.json against the GSM8K ground truth answers.
Prints a JSON result line as the last stdout output.
"""

import json
import re
import sys
from datasets import load_dataset

NUM_EXAMPLES = 50
PREDICTIONS_FILE = "predictions.json"


def extract_ground_truth(answer_text: str) -> str:
    """Extract the numeric answer from GSM8K's answer field.

    GSM8K answers end with '#### <number>'.
    """
    match = re.search(r"####\s*(-?[\d,]+\.?\d*)", answer_text)
    if match:
        return match.group(1).replace(",", "")
    return ""


def normalize_number(s: str | None) -> str | None:
    """Normalize a numeric string for comparison."""
    if s is None:
        return None
    s = s.strip().replace(",", "")
    try:
        # Convert to float then back to handle things like "3.0" == "3"
        val = float(s)
        if val == int(val):
            return str(int(val))
        return str(val)
    except ValueError:
        return s


def main():
    # Load predictions
    try:
        with open(PREDICTIONS_FILE) as f:
            predictions = json.load(f)
    except FileNotFoundError:
        print(f"Error: {PREDICTIONS_FILE} not found. Run train.py first.", file=sys.stderr)
        print(json.dumps({"score": 0.0, "metrics": {"error": "predictions.json not found"}}))
        sys.exit(1)

    # Load ground truth
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    dataset = dataset.select(range(NUM_EXAMPLES))

    correct = 0
    total = len(predictions)

    for pred in predictions:
        idx = pred["index"]
        ground_truth = extract_ground_truth(dataset[idx]["answer"])
        predicted = pred.get("predicted_answer")

        gt_normalized = normalize_number(ground_truth)
        pred_normalized = normalize_number(predicted)

        if gt_normalized is not None and pred_normalized is not None and gt_normalized == pred_normalized:
            correct += 1

    accuracy = correct / total if total > 0 else 0.0

    # Final JSON line — this is what the Modal eval runner reads
    result = {
        "score": round(accuracy, 4),
        "metrics": {
            "correct": correct,
            "total": total,
            "accuracy": round(accuracy, 4),
        },
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
