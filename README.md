# Qwen2.5 on GSM8K — Demo Challenge

Improve a small language model's accuracy on grade-school math problems.

## Setup

The workspace runs `setup.sh` automatically on first launch. If you need to re-run it:

```bash
bash setup.sh
```

## How it works

- **Model**: [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) — a small model that fits on a T4 GPU
- **Dataset**: [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (test split, first 50 examples) — grade-school math word problems
- **Your job**: Edit `train.py` to improve the model's accuracy at answering these problems

## Running

Generate predictions:

```bash
python train.py
```

This saves results to `predictions.json`.

Run evaluation:

```bash
python eval/run_eval.py
```

This compares your predictions against ground truth and prints your score.

## Ideas to try

- Add few-shot examples to the prompt
- Use chain-of-thought prompting
- Adjust generation parameters (temperature, top_p, max_new_tokens)
- Improve the answer extraction logic
- Try different prompt formats
