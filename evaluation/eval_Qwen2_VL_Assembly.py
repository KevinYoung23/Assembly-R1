import os
import re
import copy
import torch
import string
import argparse
from tqdm import tqdm
import json_tricks as json
from datasets import load_dataset
from peft import PeftModel, PeftConfig
from qwen_vl_utils import process_vision_info
from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from math_verify import parse, verify, LatexExtractionConfig, ExprExtractionConfig, StringExtractionConfig

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', default='Qwen/Qwen2-VL-2B-Instruct', type=str) # Base model: "Qwen/Qwen2-VL-2B-Instruct"
    parser.add_argument('--dataset_json', default='data/vqa_data_512/vqa_dataset_alpaca_test_shuffled.json', type=str) # 
    parser.add_argument('--bs', default=8, type=int) # reduce it if GPU OOM
    parser.add_argument('--output_dir', default="results", type=str)
    parser.add_argument("--precomputed_json", type=str)
    parser.add_argument("--use_reasoning_prompt", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--finetuning_type", default='lora', type=str, choices=['lora', 'full', 'grpo'])

    return parser.parse_args()

def extract_answer(args, output_str):
    # the reasoning model returns the answer in <answer> tags
    # the SFT model returns the answer only, without <answer> tags
    if args.finetuning_type == 'full' or args.finetuning_type == 'lora':
        answer = output_str
    elif args.finetuning_type == 'grpo':
        if args.use_reasoning_prompt:
            answer_pattern = r"<answer>\s*(.*?)\s*</answer>"
            match = re.search(answer_pattern, output_str)
            if match:
                answer = match.group(1)
            else:
                # print(f"Warning: No answer found in output: {output_str}")
                answer = None
        else:
            answer = output_str
    else:
        raise ValueError(f"Unknown finetuning type: {args.finetuning_type}")
    
    return answer

def get_reasoning_length(args, output_str):
    # calculate the length of reasoning process by counting the number of tokens in <think> tags
    reasoning_hack = 0
    if args.finetuning_type == 'full' or args.finetuning_type == 'lora':
        return 0, reasoning_hack
    elif args.finetuning_type == 'grpo':
        reasoning_pattern = r"<think>\s*(.*?)\s*</think>"
        match = re.search(reasoning_pattern, output_str)
        if match:
            reasoning = match.group(1)
            reasoning_length = len(reasoning.split())
        else:
            if '<think>' in output_str and '</think>' not in output_str:
                reasoning_length = 0
                reasoning_hack = 1
            else:
                # print('Warning: No reasoning found in output: {output_str}')
                reasoning_length = 0
        return reasoning_length, reasoning_hack
    
def check_answer(gt, short_response):
    # Normalize the text: lowercase and remove punctuation
    translator = str.maketrans('', '', string.punctuation)
    gt_normalized = gt.lower().translate(translator)
    short_response_normalized = short_response.lower().translate(translator)
    
    # Split into words
    gt_list = gt_normalized.split()
    short_response_list = short_response_normalized.split()
    
    # Convert to sets
    gt_set = set(gt_list)
    short_response_set = set(short_response_list)
    # if all gt words are in the short response, return True
    if gt_set.issubset(short_response_set):
        return True
    else:
        return False
                

if __name__ == "__main__":
    args = parse_arguments()
    
    # load the dataset
    vqa = load_dataset('json', data_files={'test': args.dataset_json}, split='test')
    MODEL_PATH=args.model_path
    BSZ=args.bs
    OUTPUT_DIR=args.output_dir
    PRECOMPUTED_RESULT=args.precomputed_json
    
    # create a dict to lint the task to its category
    category_task = {
        'Part Recognition' : ['Single Part Recognition MCQ', 
                              'Part Set Completeness YN', 
                              'Missing Part Recognition MCQ'],
        'Part Connection' : ['First Pair Assembly MCQ',
                                'First Pair Assembly YN', 
                                'Connection After Installation MCQ', 
                                'Dissemble First MCQ'],
        'Object Recognition' : ['Object Recognition MCQ'],
        'General Assembly': ['Installation Completed YN',
                             'Action Recognition MCQ', 
                             'Action Recognition YN', 
                             'Next Step MCQ', 
                             'Installation Preparation MCQ', 
                             'Installation Assembly MCQ',
                             'Ready For Installation YN']
    }
    correct_counter = 0
    counter_task = {
        'Single Part Recognition MCQ' : 0,
        'Part Set Completeness YN' : 0,
        'Missing Part Recognition MCQ' : 0, 
        'First Pair Assembly MCQ' : 0, 
        'First Pair Assembly YN' : 0, 
        'Connection After Installation MCQ' : 0,
        'Dissemble First MCQ' : 0,
        'Object Recognition MCQ': 0, 
        'Installation Completed YN': 0, 
        'Action Recognition MCQ' : 0, 
        'Action Recognition YN' : 0, 
        'Next Step MCQ' : 0,
        'Installation Preparation MCQ' : 0, 
        'Installation Assembly MCQ' : 0,
        'Ready For Installation YN' : 0, 
    }
    
    counter_correct = copy.copy(counter_task)
    final_output = []
    
    if not PRECOMPUTED_RESULT:
        template_path = os.path.join(MODEL_PATH, 'chat_template.json')
        if os.path.exists(template_path):
            print(f"Template found at {template_path}.")
        else:
            from huggingface_hub import hf_hub_download
            hf_hub_download(repo_id="Qwen/Qwen2-VL-2B-Instruct", filename='chat_template.json', local_dir=MODEL_PATH)
            print(f"Template downloaded for {MODEL_PATH}.")
        
        # load the model, depending on the finetuning type
        if args.finetuning_type == 'lora':
            # load the base model
            base_model = Qwen2VLForConditionalGeneration.from_pretrained(
                MODEL_PATH,
                torch_dtype=torch.bfloat16,
                # attn_implementation="flash_attention_2",
                # attn_implementation="sdpa",
                device_map="auto",
            )
            # load lora config
            model = PeftModel.from_pretrained(base_model, MODEL_PATH)
        else:
            if args.finetuning_type != 'full' and args.finetuning_type != 'grpo':
                raise ValueError(f"Unknown finetuning type: {args.finetuning_type}")
            # load the full model
            model = Qwen2VLForConditionalGeneration.from_pretrained(
                MODEL_PATH,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
        
        model.eval()
        # default processor
        processor = AutoProcessor.from_pretrained(MODEL_PATH)
        processor.tokenizer.padding_side = 'left'
        
        resp_messages = []
        # assert len(vqa) == 1500
        for i, example in tqdm(enumerate(vqa)):
            if args.use_reasoning_prompt and args.finetuning_type == 'grpo':
                resp_prompt = example['instruction'] + "\nOutput the thinking process in <think> </think> and final answer in <answer> </answer> tags."
            elif not args.use_reasoning_prompt and args.finetuning_type == 'grpo':
                resp_prompt = example['instruction'] + "\nOutput the final answer directly"
            else:
                resp_prompt = example['instruction']
            
            resp_message = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": example['images'][0],
                        },
                        {"type": "text", "text": resp_prompt},
                    ],
                }
            ]
            resp_messages.append(resp_message)
            
        # List to store all answers
        all_resp_outputs = []
        # process the data in batches
        
        def generate_batch(batch_messages, temp):
            # preparation for inference
            text = [processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in batch_messages]
            images_inputs, video_inputs = process_vision_info(batch_messages)
        
            inputs = processor(
                text=text,
                images=images_inputs, 
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to("cuda")
            
            # Inference: Generation of the output
            with torch.no_grad():
                generated_ids = model.generate(**inputs, use_cache=True, max_new_tokens=1024, do_sample=False)
            
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            batch_output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            return batch_output_text
        
        temp = 0.7

        for i in tqdm(range(0, len(resp_messages), BSZ)):
            
            batch_resp_output = generate_batch(resp_messages[i:i + BSZ], temp)
            
            all_resp_outputs.extend(batch_resp_output)
            
        # save the answers
        checkpoint_num = os.path.basename(MODEL_PATH)
        output_dir = os.path.join(OUTPUT_DIR, checkpoint_num)
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, 'inference_results.json')
        with open(output_file, 'w') as f:
            json.dump(all_resp_outputs, f, indent=4)
            print(f"Saved {len(all_resp_outputs)} samples to {output_file}")
    else:
        with open(PRECOMPUTED_RESULT, "r") as f:
            result = json.load(f)
        all_resp_outputs = result
    
    reasoning_total_length = 0
    reasoning_total_hack = 0
    for i, (input_example, model_resp_output) in enumerate(zip(vqa, all_resp_outputs)):
        # get the gt answer and the model answer
        gt = input_example['output']
        model_answer = extract_answer(args, model_resp_output)
        
        reasoning_length, reasoning_hack = get_reasoning_length(args, model_resp_output)
        reasoning_total_length += reasoning_length
        reasoning_total_hack += reasoning_hack    
        
        # get the task type and task content
        task_type = input_example['question_type']
        task_content = input_example['question_content']
        
        task = task_content + ' ' + task_type
        
        if not model_answer:
            # print(f"Warning: No answer found for example {i}")
            short_response = model_resp_output
        else:
            short_response = model_answer
        
        # process the answer and gt for special questions
        def process_gt_answer(short_response, gt):
            if 'Yes, ' in gt:
                gt = gt.split(', ')[1]
                gt_list = gt.split(' ')[1:]
                gt = ' '.join(gt_list)
                # print("=============================================================")
                # print(f"GT: {gt}")
                # print(f"Short Response: {short_response}")
                return short_response, gt
            elif 'No, ' in gt:
                gt = gt.split(', ')[1]
                gt_list = gt.split(' ')[1:-1]
                gt = ' '.join(gt_list)
                # print("=============================================================")
                # print(f"GT: {gt}")
                # print(f"Short Response: {short_response}")
                return short_response, gt
            # elif ',' in short_response and ',' in gt:
            #     short_response = [s.strip() for s in short_response.split(',')]
            #     gt = [s.strip() for s in gt.split(',')]
            #     short_response = ', '.join(short_response)
            #     gt = ', '.join(gt)
            #     return short_response, gt
            else:
                return short_response, gt
        short_response, gt = process_gt_answer(short_response, gt)
            
        
        parsed_answer = [gt, gt.lower()]
        
        correct = 0
        if verify(target=short_response, gold=parsed_answer):
            correct = 1
            correct_counter += 1
            counter_correct[task] +=1
        elif 'first' in short_response or 'please' in short_response:
            if check_answer(gt, short_response):
                correct = 1
                correct_counter += 1
                counter_correct[task] += 1
            # print(gt)
            # print(short_response)
            # print(correct)
        elif task in category_task['Part Connection'] and len(short_response) < 20:
            # get all letters in the short response
            short_response_letter = re.findall(r'\b[A-Z]\b', short_response)
            # get all letters in the gt
            gt_letter = re.findall(r'\b[A-Z]\b', gt)
            if set(short_response_letter).issubset(set(gt_letter)) and short_response_letter != []:
                # print(short_response_letter)
                # print(gt_letter)
                # print(short_response)
                # print(gt)
                correct = 1
                correct_counter += 1
                counter_correct[task] += 1
        else:
            correct = 0
        
        counter_task[task] +=1
        
        result = {
            'question': input_example['instruction'],
            "task": task,
            'ground_truth': gt,
            'response': model_resp_output,
            "model_answer": short_response,
            "correct": correct,
        }
        final_output.append(result)
        
    print(f"Avg reasoning length: {reasoning_total_length/len(vqa)}")
    print(f"Total reasoning hack: {reasoning_total_hack}")
        
    acc = {"Total Accuracy:": correct_counter / len(vqa)}
    
    for k, v in counter_task.items():
        if counter_task[k] == 0:
            acc[k] = 0
        else: 
            acc[k] = counter_correct[k] / counter_task[k]
        acc[k + '_count'] = counter_task[k]
    
    # save the final output
    checkpoint_num = os.path.basename(MODEL_PATH)
    output_dir = os.path.join(OUTPUT_DIR, checkpoint_num)
    # os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, 'eval_results.json')
    with open(output_file, 'w') as f:
        json.dump({
            'results': final_output,
            'accuracy': acc,
            'args': vars(args), 
            'counter_task': counter_task,
            'counter_correct': counter_correct
        }, f, indent=4)
        print(f"Saved {len(final_output)} samples to {output_file}")