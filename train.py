"""
Qwen2.5-0.5B on GSM8K — Starter Challenge

Your goal: improve the model's accuracy on grade-school math problems.
Ideas to try:
  - Better prompts (few-shot examples, chain-of-thought, etc.)
  - Tweak generation parameters (temperature, max_new_tokens)
  - Post-process model outputs to extract answers more reliably

Run:  python train.py
Eval: python eval/run_eval.py
"""

import json
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

NUM_EXAMPLES = 50
MODEL_NAME = "Qwen/Qwen2.5-0.5B"
OUTPUT_FILE = "predictions.json"


def extract_number(text: str) -> str | None:
    """Extract the last number from the model's output."""
    # Look for numbers (possibly negative, with commas or decimals)
    numbers = re.findall(r"-?[\d,]+\.?\d*", text)
    if numbers:
        return numbers[-1].replace(",", "")
    return None


def build_prompt(question: str) -> str:
    """Build the prompt for the model. Modify this to improve accuracy!"""
    return (
        f"Solve the following math problem. "
        f"Give your final numeric answer on the last line.\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )


def main():
    print(f"Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    print(f"Loading GSM8K dataset (first {NUM_EXAMPLES} examples)")
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    dataset = dataset.select(range(NUM_EXAMPLES))

    predictions = []
    for i, example in enumerate(dataset):
        question = example["question"]
        prompt = build_prompt(question)

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
            )

        generated = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

        predicted_answer = extract_number(generated)
        predictions.append({
            "index": i,
            "question": question,
            "model_output": generated.strip(),
            "predicted_answer": predicted_answer,
        })

        print(f"[{i+1}/{NUM_EXAMPLES}] predicted={predicted_answer}")

    with open(OUTPUT_FILE, "w") as f:
        json.dump(predictions, f, indent=2)

    print(f"\nPredictions saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
