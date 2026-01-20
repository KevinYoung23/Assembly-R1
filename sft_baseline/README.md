# Assembly-V1 (SFT Baseline)

This folder stores everything needed to reproduce the supervised fine-tuning baseline on top of `Qwen/Qwen2-VL-2B-Instruct` using [LLaMA-Factory](https://llamafactory.readthedocs.io/en/latest/getting_started/sft.html).

## 1. Clone / install LLaMA-Factory

```bash
git clone https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics,deepspeed]"
```

Set `LLAMAF_HOME` to the absolute path of this clone:

```bash
export LLAMAF_HOME=/path/to/LLaMA-Factory
```

## 2. Register the Assembly dataset

1. Copy `sft_baseline/datasets/dataset_info.json` into `LLaMA-Factory/data/dataset_info.json` (or merge the JSON entries if you already have custom datasets).
2. Point `file_name` to your full training JSON (e.g., `vqa_3D_assembly_train.json`, see `data_samples/vqa_sample.json` for the schema).
3. Place the actual JSON + image folders under `LLaMA-Factory/data/` or update the relative paths accordingly.

## 3. Run full fine-tuning

```bash
cd /path/to/assembly-open-release
bash sft_baseline/scripts/train_full_sft.sh --output_dir /abs/path/to/save_dir
```

All additional arguments are forwarded to `llamafactory-cli train`, so you can append items such as `--per_device_train_batch_size 2`. The default config (`cfg/qwen2vl_full_sft.yaml`) enables:

- full-parameter SFT (no freezing)
- BF16 training with ZeRO-3 (`ds_z3_config.json`)
- 20,480 token cutoff and 2× gradient accumulation
- WandB logging (set `WANDB_API_KEY` before launching, or change `report_to` to `none`).

Feel free to duplicate the YAML if you want LoRA or QLoRA variants—only the dataset block needs to stay consistent across experiments.
