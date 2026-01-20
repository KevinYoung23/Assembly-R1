# Assembly-R1 (GRPO) Training

This folder is a cleaned copy of the RL pipeline used to train Assembly-R1 on top of `Qwen/Qwen2-VL-2B-Instruct`.

## 1. Environment

```bash
cd rl_training
bash setup.sh
```

The script bootstraps a `conda` env called `VisualThinker`, installs the `open_r1` package in editable mode, and pins the auxiliary dependencies (transformers 4.49.0, flash-attn, qwen_vl_utils, etc.).

## 2. Data layout

Under `open-r1-multimodal`, create the expected tree

```
src/data/assembly/
├── data/vqa_data_512/...
└── vqa_3D_assembly_train.json
```

`data_samples/vqa_sample.json` at the repo root shows the JSON schema expected by the trainer.

## 3. Launch RL training

```bash
cd open-r1-multimodal
bash scripts/vis_r1_zero_assembly.sh
```

Key knobs:

- `configs/zero3.yaml` (and `zero2.yaml`) control `accelerate`/DeepSpeed topology (`num_processes`, `num_machines`, port, ZeRO stage).
- Edit `scripts/vis_r1_zero_assembly.sh` to pick visible GPUs, change run names, or point to a different dataset JSON (default: `vqa_3D_assembly_train.json`).
- The script defaults to BF16, SDPA attention, and saves checkpoints under `outputs/Qwen2-VL-2B-GRPO-Instruct-raw-Combined-<timestamp>`.

## 4. Checkpoints & evaluation

Use the utilities under `evaluation/` to score the saved checkpoints on Assembly QA or CVBench. Provide `--finetuning_type grpo` and enable `--use_reasoning_prompt` if you leave the `<think>` / `<answer>` tags enabled during reward modeling.
