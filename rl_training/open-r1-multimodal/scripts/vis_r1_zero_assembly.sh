#!/bin/bash

current_date=$(date "+%Y%m%d_%H%M%S")

export CUDA_VISIBLE_DEVICES=4,5,6,7

# 3. run your real script
export DEBUG_MODE="true" # Enable Debug if you want to see the rollout of model during RL
export LOG_PATH=./instruct-debug_log_2b-${current_date}.txt
# export CUDA_VISIBLE_DEVICES=0
export MAIN_PROCESS_PORT=29507  # Change this to an available port

accelerate launch --config_file=configs/zero3.yaml src/open_r1/grpo_assembly_newacc.py \
    --output_dir outputs/Qwen2-VL-2B-GRPO-Instruct-raw-Combined-${current_date} \
    --model_name_or_path Qwen/Qwen2-VL-2B-INSTRUCT \
    --dataset_name vqa_3D_assembly_train \
    --max_prompt_length 1024 \
    --max_completion_length 700 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --logging_steps 1 \
    --bf16 true \
    --gradient_checkpointing 1 \
    --attn_implementation sdpa \
    --max_pixels 401408 \
    --num_train_epochs 2 \
    --run_name Qwen2-VL-2B-Instruct-GRPO-raw-Combined-${current_date} \
    --save_steps 100 \
    --save_only_model true \
    --report_to wandb