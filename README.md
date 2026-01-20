# Assembly-R1 Release Kit

This repository bundles the pieces we used to reproduce the Assembly-R1 reinforcement-learning policy and the Assembly-V1 supervised baseline on top of `Qwen/Qwen2-VL-2B-Instruct`. It is organized for direct publication on GitHub: each sub-folder is self-contained, documented, and trimmed to the files that matter for training/evaluation.

![Assembly-R1 overview](imgs/teaser.png "Base model vs. GRPO vs. Assembly-R1 responses for IKEA assembly assistance")

```
assembly-open-release/
├── data_samples/                     # JSON snippet + bundled images that document the VQA schema
├── evaluation/                       # Assembly QA + CVBench evaluators
├── rl_training/                      # GRPO (Assembly-R1) code copied from open-r1-multimodal
├── environment.yml                   # Conda env pinned for both SFT and GRPO
└── sft_baseline/                     # LLaMA-Factory config + helpers for Assembly-V1
```

> **Base model**: every component expects Hugging Face's `Qwen/Qwen2-VL-2B-Instruct` weights (or derivatives) to be locally available.

## 1. Prepare datasets

- Inspect `data_samples/vqa_sample.json` to understand the JSON schema (instruction/input/output/images fields).
- Store the actual training JSON (e.g., `vqa_3D_assembly_train.json`) and the `data/vqa_data_512` image tree on disk.
- Update `sft_baseline/datasets/dataset_info.json` so that `file_name` points to your full dataset location before launching SFT.
- For RL, mirror the same JSON + image folders under `rl_training/open-r1-multimodal/src/data/assembly/`.

## 2. Assembly-V1 (SFT)

1. Create the Conda env via `conda env create -f environment.yml` (or use the shorter instructions in [environment.yml](environment.yml)), then install [LLaMA-Factory](https://llamafactory.readthedocs.io/en/latest/getting_started/sft.html) and set `LLAMAF_HOME` to that clone.
2. Merge the entries from `sft_baseline/datasets/dataset_info.json` into `LLAMAF_HOME/data/dataset_info.json`.
3. Launch training:

   ```bash
   cd /path/to/assembly-open-release
   export LLAMAF_HOME=/abs/path/to/LLaMA-Factory
   bash sft_baseline/scripts/train_full_sft.sh --output_dir /abs/path/to/save_dir
   ```

   All CLI arguments after the script call are forwarded to `llamafactory-cli train`, so feel free to override batch sizes, epochs, or logging settings. The default config lives in `sft_baseline/cfg/qwen2vl_full_sft.yaml` (full-parameter SFT, ZeRO-3, BF16, WandB logging).

## 3. Assembly-R1 (GRPO)

1. Enter `rl_training/` (after `conda activate Assembly-R1`) and run `bash setup.sh` to install `open_r1` in editable mode (plus transformers==4.49.0, flash-attn, qwen_vl_utils, math_verify, etc.).
2. Place the dataset under `rl_training/open-r1-multimodal/src/data/assembly/` as shown in `rl_training/README.md`.
3. Tune the accelerator topology in `rl_training/open-r1-multimodal/configs/zero{2,3}.yaml` and the launch options inside `scripts/vis_r1_zero_assembly.sh` (GPUs, ports, logging path, run name, dataset JSON path).
4. Start GRPO fine-tuning:

   ```bash
   cd rl_training/open-r1-multimodal
   bash scripts/vis_r1_zero_assembly.sh
   ```

   Checkpoints are saved inside `outputs/` and are compatible with the evaluation utilities below.

## 4. Evaluation

- `evaluation/eval_Qwen2_VL_Assembly.py` scores checkpoints on the IKEA Assembly QA benchmark. Pass `--finetuning_type full|lora|grpo` and enable `--use_reasoning_prompt` for GRPO models that emit `<think>` / `<answer>` blocks.
- `evaluation/evaluate_Qwen2_VL_CVBench.py` runs CVBench. Provide the CVBench data root and checkpoint path.
- Install the shared dependencies once via:

  ```bash
  pip install -U transformers qwen_vl_utils datasets math_verify json-tricks peft accelerate
  ```

See `evaluation/README.md` for detailed CLI examples and expected outputs.
