# Evaluation Scripts

This folder collects the Python utilities that we used to evaluate both the SFT baseline (Assembly-V1) and the RL policy (Assembly-R1). The scripts are self-contained and only rely on common Python packages plus the dependencies listed below.

## Python environment

```bash
pip install -U "transformers>=4.49" qwen_vl_utils datasets math_verify json-tricks peft accelerate
```

## Assembly QA benchmark

```bash
python eval_Qwen2_VL_Assembly.py \
  --model_path /path/to/checkpoint \
  --dataset_json /path/to/vqa_dataset_alpaca_test.json \
  --bs 4 \
  --output_dir results \
  --finetuning_type grpo        # use lora/full/grpo depending on the checkpoint
```

- Set `--use_reasoning_prompt` when evaluating GRPO checkpoints that emit `<think>` / `<answer>` blocks.
- The script writes model predictions and per-task accuracies (see `accuracy` block in the JSON report).

## CVBench

The CVBench evaluator expects CVBench annotations and media to already be downloaded locally. Provide the source directory and checkpoint path:

```bash
python evaluate_Qwen2_VL_CVBench.py \
  --model_path /path/to/checkpoint \
  --cvbench_root /path/to/CVBench \
  --split val \
  --output_dir results/cvbench
```

Refer to the docstrings inside each script for optional arguments such as beam search or LoRA loading.
