# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import re
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional
import cv2
import numpy as np

from datasets import load_dataset, load_from_disk, concatenate_datasets
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

from math_verify import parse, verify
from trainer import Qwen2VLGRPOTrainer
from trl import GRPOConfig, GRPOTrainer, ModelConfig, ScriptArguments, TrlParser, get_peft_config
from PIL import Image

@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'accuracy', 'format'.
    """
    reward_funcs: list[str] = field(
        default_factory=lambda: ["accuracy", "format"],
        metadata={"help": "List of reward functions. Possible values: 'accuracy', 'format'"},
    )
    max_pixels: Optional[int] = field(
        default=12845056,
        metadata={"help": "Maximum number of pixels for the image"},
    )
    min_pixels: Optional[int] = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for the image"},
    )
    freeze_llm: bool = field(
        default=False,
        metadata={"help": "Whether to freeze the LLM parameters during training"},
    )
    freeze_vision: bool = field(
        default=False,
        metadata={"help": "Whether to freeze the vision model parameters during training"},
    )


def extract_letters(text): # for RAVEN
    pattern = r'(^|\s|\[|\()([A-H])(\s|\]|\)|$)'
    matches = re.findall(pattern, text)
    return [match[1] for match in matches]

def accuracy_reward(completions, solution, **kwargs):
    """Reward function that checks if the completion is correct using either symbolic verification or exact string matching.
    For questions with multiple correct answers (detected by comma count), rewards partial correctness."""
    if isinstance(completions[0],str):
        contents = [completion for completion in completions]
    else:
        contents = [completion[0]["content"] for completion in completions]
    rewards = []
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    for content, sol in zip(contents, solution):
        reward = 0.0
        # Try symbolic verification first
        try:
            answer = parse(content)
            if float(verify(answer, parse(sol))) > 0:
                reward = 1.0
        except Exception:
            pass  # Continue to next verification method if this fails

        # If symbolic verification failed, try string matching
        if reward == 0.0:
            try:
                # Extract answer from solution if it has think/answer tags
                sol_match = re.search(r'<answer>(.*?)</answer>', sol)
                ground_truth = sol_match.group(1).strip().replace('\n', '') if sol_match else sol.strip()
                
                # Extract answer from content if it has think/answer tags
                content_match = re.search(r'<answer>(.*?)</answer>', content)
                student_answer = content_match.group(1).strip().replace('\n', '') if content_match else content.strip()
                
                # Check if this is a multiple correct answers question
                comma_count = ground_truth.count(',')
                
                if comma_count > 0:
                    if 'Yes' not in ground_truth and 'No' not in ground_truth:
                        # Multiple correct answers case
                        correct_answers = [ans.strip() for ans in ground_truth.split(',')]
                        
                        # Extract answers from student response (split by comma or space)
                        student_answers = [ans.strip() for ans in re.split(r'[,\s]+', student_answer) if ans.strip()]
                        
                        # Check if student answers is empty
                        if not student_answers:
                            reward = 0.0
                        else:
                            # Count how many student answers are in correct answers
                            correct_count = sum(1 for ans in student_answers if ans in correct_answers)
                            
                            # Check if all student answers are valid (no incorrect answers)
                            all_valid = all(ans in correct_answers for ans in student_answers)
                            
                            if all_valid and correct_count > 0:
                                reward = correct_count / len(correct_answers)
                            else:
                                reward = 0.0
                    else:
                        print('GT before:', ground_truth)
                        ground_truth = ground_truth.replace('Yes', '').replace('No', '').replace('first', '').replace(',', '').replace('please', '').strip()
                        print('GT after:', ground_truth)
                        print('Ans:', student_answer)
                        print(ground_truth in student_answer)
                        if ground_truth in student_answer:
                            reward = 1.0
                # elif 'Yes' in ground_truth or 'No' in ground_truth:
                #     ground_truth = ground_truth.replace('Yes', '').replace('No', '').replace('first', '').replace(',', '')
                else:
                    # Single correct answer case (original logic)
                    if student_answer == ground_truth:
                        reward = 1.0
                    elif extract_letters(student_answer)[-1] == ground_truth:
                        reward = 1.0

            except Exception:
                pass  # Keep reward as 0.0 if both methods fail
                
        rewards.append(reward)
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            # local_rank = int(os.getenv("LOCAL_RANK", 0))
            with open(log_path, "a") as f:
                f.write(f"------------- {current_time} Accuracy reward: {reward} -------------\n")
                f.write(f"Content: {content}\n")
                f.write(f"Solution: {sol}\n")
    return rewards

def length_reward(completions, **kwargs):
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")
    rewards = []
    for completion in completions:
        if isinstance(completions[0], str):
            token_count = len(processor.tokenizer(completion)['input_ids'])
        else:
            token_count = len(processor.tokenizer(completion[0]["content"])['input_ids'])
        
        # Calculate reward and clip to max 0.25
        reward = min(token_count * 0.005, 0.25)
        rewards.append(reward)
    
    return rewards

def format_reward(completions, **kwargs):
    """Reward function that checks if the completion has a specific format."""
    pattern = r"<think>.*?</think>\s*<answer>.*?</answer>"
    if isinstance(completions[0],str):
        completion_contents = ["<think>" + completion for completion in completions]
    else:
        completion_contents = [completion[0]["content"] for completion in completions]
    matches = [re.fullmatch(pattern, content, re.DOTALL) for content in completion_contents] 
    return [1.0 if match else 0.0 for match in matches]

def format_reward_legacy(completions, **kwargs):
    """Reward function that checks if the completion has a specific format.
    +0.5 as reward for containg the reasoning part. and +0.5 for containing the answer part.
    """
    think_pattern = r"<think>.*?</think>"
    answer_pattern = r"<answer>.*?</answer>"
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    if isinstance(completions[0],str): 
        completion_contents = ["<think>" + completion for completion in completions]
    else:
        completion_contents = [completion[0]["content"] for completion in completions]
    rewards = []
    for content in completion_contents:
        reward = 0.0
        if re.search(think_pattern, content, re.DOTALL):
            reward += 0.5
        if re.search(answer_pattern, content, re.DOTALL):
            reward += 0.5
        rewards.append(reward)

        # Log to file
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            with open(log_path, "a") as f:
                f.write(f"------------- {current_time} Format reward: {reward} -------------\n")
                f.write(f"Content: {content}\n")
    return rewards

def reasoning_chain_reward(completions, **kwargs):
    """Reward function that checks if the reasoning contains logical chain words.
    Returns 1.0 if logical chain words are found, 0.0 otherwise."""
    # Logical chain keywords
    chain_patterns = r"first|then|therefore|because|thus|hence|so|consequently|next|finally|meanwhile|however|moreover|furthermore|additionally"
    
    if isinstance(completions[0], str):
        completion_contents = [completion for completion in completions]
    else:
        completion_contents = [completion[0]["content"] for completion in completions]
    
    rewards = []
    for content in completion_contents:
        reward = 0.0
        # Check if content has logical chain words
        if re.search(chain_patterns, content, re.IGNORECASE):
            reward = 0.5
        rewards.append(reward)
    
    return rewards

def answer_after_reasoning_reward(completions, solution, **kwargs):
    """Reward function that checks if the answer appears in reasoning after logical chain words.
    Returns 0.5 if answer content is mentioned in <think> section after chain words.
    Returns 0.0 otherwise."""
    # Logical chain keywords that should come before the answer
    chain_words = r"thus|therefore|so|hence|consequently|finally"
    
    if isinstance(completions[0], str):
        completion_contents = [completion for completion in completions]
    else:
        completion_contents = [completion[0]["content"] for completion in completions]
    
    rewards = []
    for content, sol in zip(completion_contents, solution if solution else [None] * len(completion_contents)):
        reward = 0.0
        try:
            # Extract the think section
            think_match = re.search(r'<think>(.*?)</think>', content, re.DOTALL)
            if think_match:
                think_section = think_match.group(1)
                
                # Extract expected answer from solution
                if sol:
                    sol_match = re.search(r'<answer>(.*?)</answer>', sol)
                    expected_answer = sol_match.group(1).strip() if sol_match else sol.strip()
                    
                    # Check if chain word exists before answer mention in think section
                    # Find position of chain word
                    chain_match = re.search(chain_words, think_section, re.IGNORECASE)
                    if chain_match:
                        chain_pos = chain_match.start()
                        text_after_chain = think_section[chain_pos:]
                        
                        # Check if answer is mentioned after chain word
                        if expected_answer.lower() in text_after_chain.lower():
                            reward = 0.5
        except Exception:
            pass
        
        rewards.append(reward)
    
    return rewards



reward_funcs_registry = {
    "accuracy": accuracy_reward,
    "format": format_reward,
    "length": length_reward,
    "logic": reasoning_chain_reward,
    "answer_after_reasoning": answer_after_reasoning_reward,

}

def main(script_args, training_args, model_args):
    # Get reward functions
    reward_funcs = [reward_funcs_registry[func] for func in script_args.reward_funcs]

    # Check if the model is a base model
    base_model_prompt = False
    if model_args.model_name_or_path.split("/")[-1] == "Qwen2-VL-2B" or "Base" in model_args.model_name_or_path:
        base_model_prompt = True
    
    if base_model_prompt:
        print("Using base model prompt")
    else:
        print("NOT using base model prompt")
    
    QUESTION_TEMPLATE = "{Question}  Output the thinking process in <think> </think> and final answer (option) in <answer> </answer> tags."
    
    def make_conversation_sat(example, dataset_prefix, base_model_prompt=False):
        if base_model_prompt:
            # image = Image.open(dataset_prefix + example["images"][0])
            # question = example["messages"][0]["content"]
            # question = question.replace("<image>", "")
            # prompt = f'A conversation between User and Assistant. The user asks a question about the image, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer.\nUser: {question} \nAssistant: Let me solve this step by step.\n<think>'

            # return {"image": image,
            #     "prompt": [
            #                 {"type": "image"},
            #                 {"type": "text", "text": "<image>" + prompt}],
            #     "solution":  "<answer>" + example["messages"][1]["content"] + "</answer>", 
            # }
            raise NotImplementedError("Base model prompt is not implemented for assembly dataset.")
        else:
            image = Image.open(dataset_prefix + example["images"][0])
            return {"image": image,
                "image_path": example["images"][0], # is this important? since we already have the image
                "prompt": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": QUESTION_TEMPLATE.format(Question=example["instruction"])},
                        ],
                    },
                ],
                "solution":  "<answer>" + example["output"] + "</answer>", 
            }
    dataset_prefix = "../data/assembly/"
    dataset_path = "../data/assembly/vqa_3D_assembly_train.json"
    
    import json
    # load json file 
    with open(dataset_path, 'r') as f:
        assembly_dataset = json.load(f)
    
    ######## WARNING! REMOVE THIS LATER ########
    # assembly_dataset = assembly_dataset[:250] # we use 250 samples for debugging.

    dataset = [make_conversation_sat(sample, dataset_prefix, base_model_prompt) for sample in assembly_dataset]
    dataset = {'train': dataset}

    trainer_cls = Qwen2VLGRPOTrainer

    # Initialize the GRPO trainer
    trainer = trainer_cls(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
        peft_config=get_peft_config(model_args),
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
    )
    
    if script_args.freeze_vision:
        trainer.model.visual.requires_grad_ = False
    elif script_args.freeze_llm:
        trainer.model.model.requires_grad_ = False
    # Train and push the model to the Hub
    trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    print("==============================================")
    print("Script arguments:", script_args)
    print("==============================================")
    print("Training arguments:", training_args)
    print("==============================================")
    print("Model arguments:", model_args)
    print("==============================================")
    main(script_args, training_args, model_args)
