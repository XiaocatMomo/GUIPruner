import json
import os
import re
import torch
import numpy as np
import cv2
from tqdm import tqdm
from transformers import AutoProcessor
from src.training.my_qwen_vl_utils import process_vision_info_with_resize
import argparse

IGNORE_INDEX = -100
DEFAULT_IM_START_TOKEN = "<|im_start|>"
DEFAULT_IM_END_TOKEN = "<|im_end|>"
DEFAULT_IMAGE_TOKEN = "<|image_pad|>"
DEFAULT_VIDEO_TOKEN = "<|video_pad|>"
LLAVA_IMAGE_TOKEN = "<image>"
LLAVA_VIDEO_TOKEN = "<video>"
VISION_START_TOKEN = "<|vision_start|>"
VISION_END_TOKEN = "<|vision_end|>"
SYSTEM_MESSAGE = "You are a helpful assistant."


PROMPT_ORIGIN = "Please generate the next move according to the instruction, previous actions, previous ui screenshot and current ui screenshot. Instruction: {}.\n"
from PIL import Image, ImageDraw
import torch
import time
import datetime
from src.UIElementDetector import UIElementDetector
from src.qwen3vl_action_parse import extract_action
from pathlib import Path
import math

def write_json(data, file_path):
    with open(file_path, 'w', encoding='utf-8') as file:
        json.dump(data, file, indent=4)

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1','True'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0','False'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


parser = argparse.ArgumentParser(description='Specify paths for saving and loading models.')


parser.add_argument('--save_path', type=str, default="./output/GUIOdyssey/Qwen2_5-VL/4AI_baseline_lora",
                    help='The path where the model will be saved')
parser.add_argument('--model_path', type=str, default="./Qwen2_5-VL-finetune-code/Models/odysssey_baseline_lora",
                    help='The path where the model is loaded from')

parser.add_argument('--his_num', type=int, default=4,
                    help='History length for evaluation')
parser.add_argument('--test_file', type=str, 
                    default="./data/data_process/guiodyssey_standard_test_high_llavaformat.json",
                    help='Path to test dataset file')


parser.add_argument('--exp_mode', type=int, default=1)
parser.add_argument('--way', type=str, default='ours')


parser.add_argument('--history_retention_ratio', type=float, default=0.1)
parser.add_argument('--current_retention_ratio', type=float, default=0.75)




parser.add_argument('--keep_all_his', type=str2bool, default=False)
parser.add_argument('--min_weight', type=float, default=0.2)
parser.add_argument('--pruner_layer', type=int, default=14,
                    help='pruner_layer')

parser.add_argument('--bg_attn_ratio', type=float, default=0.5)


device = 'cuda:0'

args = parser.parse_args()


from transformers import AutoConfig
model_type = getattr(AutoConfig.from_pretrained(args.model_path), "model_type", "")

if model_type == "qwen3_vl":
    print(f"-------------Qwen3-VL (GUI-Owl-1.5)---------------")
    from src.model_file.qwen3_vl.qwen3vl_ours import (
        Qwen3VLForConditionalGeneration_ours,
    )
    model = Qwen3VLForConditionalGeneration_ours.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map=device, attn_implementation="flash_attention_2"
    )
elif "Qwen2_5-VL" in args.model_path:
    print(f"-------------Qwen2_5-VL---------------")
    from src.model_file.qwen2_5_vl.qwen2_5vl_ours import (
        Qwen2_5_VLForConditionalGeneration_ours,
    )
    model = Qwen2_5_VLForConditionalGeneration_ours.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map=device,
    )
else:
    from src.model_file.qwen2_vl.qwen2vl_ours import (
        Qwen2VLForConditionalGeneration_ours,
  )
    model = Qwen2VLForConditionalGeneration_ours.from_pretrained(
        args.model_path , torch_dtype=torch.bfloat16, device_map=device,attn_implementation="flash_attention_2"
    )


model.bg_attn_ratio = args.bg_attn_ratio
model.pruner_layer = args.pruner_layer
model.current_retention_ratio = args.current_retention_ratio



start_time = time.time()
current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
filename = f"{args.way}_accuracy_results_{current_time}.txt"


os.makedirs(args.save_path, exist_ok=True)

if args.pruner_layer == -1:
    args.save_path = os.path.join(args.save_path, f"ours")
    
else:
    args.save_path = os.path.join(args.save_path, f"ours_drop_{args.pruner_layer}")

os.makedirs(args.save_path, exist_ok=True)

file_path = os.path.join(args.save_path,filename)

json_name = f"{args.way}_step_results_{current_time}.json"
json_path = os.path.join(args.save_path,json_name)

with open(file_path, 'a', encoding='utf-8') as f:



    line_way = f"way: {args.way}"
    print(line_way); f.write(line_way + "\n")
    
    if args.way == 'ours':

        line1 = f"min_weight: {args.min_weight}"
        line2 = f"history_retention_ratio: {args.history_retention_ratio}"
        line3 = f"current_retention_ratio: {args.current_retention_ratio}"
        line4 = f"bg_attn_ratio: {model.bg_attn_ratio}"

        print(line1); print(line2); print(line3); print(line4); 
        f.write(line1 + "\n"); f.write(line2 + "\n")
        f.write(line3 + "\n"); f.write(line4 + "\n")



min_pixels = 200704
max_pixels = 1003520

if model_type == "qwen3_vl":
    processor = AutoProcessor.from_pretrained(args.model_path)
elif "Qwen2_5-VL" in args.model_path or "Qwen2.5-VL" in args.model_path:
    processor = AutoProcessor.from_pretrained("./data/models/Qwen2.5-VL-7B-Instruct")
else:
    processor = AutoProcessor.from_pretrained("./data/models/Qwen2-VL-2B-Instruct")


def get_image_info(image_path, min_pixel=256 * 28 * 28, max_pixel=1280 * 28 * 28):
    """Process image for model input"""
    
    messages = [
        {"role": "user", 
         "content": [
             {
                "type": "image", 
                "image": image_path,
                "min_pixels": min_pixel,
                "max_pixels": max_pixel,
            }
            ]
        }
    ]

    image_input, _ = process_vision_info_with_resize(messages)
    return image_input[0]


def TAR(history_images, min_weight=0.1, retention_ratio=0.5, patch_size=28):

    if not history_images:
        return []

    if retention_ratio == 1.0:
        return history_images
    N = len(history_images)
    
    
    total_original_tokens = 0
    for img in history_images:
        w, h = img.size
        
        tokens = (w * h) / (patch_size ** 2)
        total_original_tokens += tokens
        
  
    target_total_budget = total_original_tokens * retention_ratio
    

    if N == 1:
        weights = [1.0]
    else:
        weights = [min_weight + (1.0 - min_weight) * (i / (N - 1)) for i in range(N)]
    
    
    total_weight = sum(weights)
    normalized_weights = [w / total_weight for w in weights]
    
    processed_images = []
    
    
    for i, img in enumerate(history_images):
        W_raw, H_raw = img.size
        
        
        allocated_tokens = target_total_budget * normalized_weights[i]
        
        
        target_area = allocated_tokens * (patch_size ** 2)
        
        
        aspect_ratio = H_raw / W_raw
        
        
        W_new = math.sqrt(target_area / aspect_ratio)
        H_new = W_new * aspect_ratio
        
        
        W_final = max(patch_size, int(round(W_new / patch_size) * patch_size))
        H_final = max(patch_size, int(round(H_new / patch_size) * patch_size))
        
        
        resized_img = img.resize((W_final, H_final), resample=Image.BICUBIC)
        
        processed_images.append(resized_img)
        
    return processed_images


def calculate_f1_score(predicted_str, ground_truth_str):
    predicted_tokens = set(predicted_str.lower().split())
    ground_truth_tokens = set(ground_truth_str.lower().split())
    
    common_tokens = predicted_tokens.intersection(ground_truth_tokens)
    if len(predicted_tokens) == 0:
        precision = 0
    else:
        precision = len(common_tokens) / len(predicted_tokens)
    if len(ground_truth_tokens) == 0:
        recall = 0
    else:
        recall = len(common_tokens) / len(ground_truth_tokens)
    
    if precision + recall == 0:
        f1_score = 0
    else:
        f1_score = 2 * (precision * recall) / (precision + recall)
    return f1_score

def preprocess_json_string(s):

    s = re.sub(r'\"click_point\":\s*\((\d+),\s*(\d+)\)', r'"click_point": [\1, \2]', s)
    
    s = re.sub(r'\"click_point\":\s*\"\((\d+),\s*(\d+)\)\"', r'"click_point": [\1, \2]', s)
    
    return s

QWEN3VL_SYSTEM_PROMPT = (
    "You are a GUI agent operating an Android phone. You are given a task instruction, "
    "the current UI screenshot, and optionally previous screenshots together with the actions "
    "already taken. Predict the SINGLE next action.\n"
    "\n"
    "Output rules:\n"
    "- Respond with ONE line of compact JSON and nothing else. Your reply MUST start with '{' and end with '}'.\n"
    "- Do NOT add any prefix (such as 'Action:'), reasoning, explanation, markdown, or code fence.\n"
    "- \"action\" is the action name (a string). Only use the action names listed below.\n"
    "- Coordinates are integers in a 0-1000 normalized space (x: left->right, y: top->bottom) "
    "and MUST be written as a parenthesis tuple, e.g. \"coordinate\": (500, 300).\n"
    "\n"
    "Action space (GUI-Odyssey):\n"
    "- Click an element: {\"action\": \"click\", \"coordinate\": (x, y)}\n"
    "- Long press an element: {\"action\": \"long_press\", \"coordinate\": (x, y)}\n"
    "- Type text: {\"action\": \"type\", \"text\": \"text to type\"}\n"
    "- Scroll (swipe) the screen: {\"action\": \"scroll\", \"direction\": \"up|down|left|right\"}\n"
    "- Press back: {\"action\": \"navigate_back\"}\n"
    "- Press home: {\"action\": \"navigate_home\"}\n"
    "- Open recent apps (app switch): {\"action\": \"recent_apps\"}\n"
    "- Task complete: {\"action\": \"task_complete\"}\n"
    "- Task incomplete: {\"action\": \"task_impossible\"}"
)



def generate_grounding(image_paths, query):
    """Generate action prediction from model"""
    messages = []
    if model_type == "qwen3_vl":
        messages.append({"role": "system", "content": [{"type": "text", "text": QWEN3VL_SYSTEM_PROMPT}]})
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": query},
            ],
        }
    )

    images = [] 
    keep_indices_list=[]
    
    
    for idx, image_file in enumerate(image_paths):
        img_info = get_image_info(image_file)
        images.append(img_info)

        if args.way == 'ours':
            if image_file != image_paths[-1]:
                continue
        
        if args.way != 'ours':
            continue
        
        if args.exp_mode == 1:
            merge_size = model.config.vision_config.spatial_merge_size
            patch_size = merge_size * model.config.vision_config.patch_size
            
            img_cv = cv2.imread(image_file)
            if img_cv is None:
                print(f"Failed to read image: {image_file}")
                exit()
            
            resized_w, resized_h = img_info.size
            
            ui_detector = UIElementDetector(min_area=200, max_area=50000)
            dense_patch_labels = ui_detector.generate_dense_patch_labels(
                img_cv, 
                resized_h=resized_h, 
                resized_w=resized_w,
                patch_size=patch_size,
                nearby_distance=20
            )
            
            keep_indices = torch.tensor(dense_patch_labels)
            keep_indices_list.append(keep_indices)
            

    if len(keep_indices_list) > 0:
        keep_indices_list = torch.cat(keep_indices_list,dim=0).to(device)
    else:
        keep_indices_list = None



    history_image = images[:-1]
    merge_size = model.config.vision_config.spatial_merge_size
    patch_size = merge_size * model.config.vision_config.patch_size
    processed_history_images = TAR(
        history_image, 
        min_weight=args.min_weight,
        retention_ratio=args.history_retention_ratio,
        patch_size=patch_size
    )
    
    images[:-1] = processed_history_images
    
    
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    text = text.replace(LLAVA_IMAGE_TOKEN, VISION_START_TOKEN+DEFAULT_IMAGE_TOKEN+VISION_END_TOKEN)
    inputs = processor(
        text=[text],
        images=images,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(device)


    generated_ids = model.generate(**inputs, max_new_tokens=128, keep_indices=keep_indices_list)

    
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )[0][0:-10]


    return output_text

def main():
    
    print(f"Starting GUI Odyssey evaluation...")
    print(f"Model path: {args.model_path}")
    print(f"Test file: {args.test_file}")
    print(f"History length: {args.his_num}")
    
    
    if not os.path.exists(args.test_file):
        raise FileNotFoundError(f"Test file not found: {args.test_file}")
    
    with open(args.test_file, 'r') as f:
        all_test_data = json.load(f)

    test_data = all_test_data
    
    print(f"Loaded {len(test_data)} test samples")
    
    outputs = []
    img_not_found = 0
    
    
    for sample_idx, sample in enumerate(tqdm(test_data, desc="Evaluating")):
        try:
            conversations = sample.get("conversations", [])
            image_paths = sample.get("image", [])
            
            if len(conversations) < 2 or len(image_paths) < 1:
                print(f"Warning: Sample {sample_idx} has insufficient data")
                continue
            

            user_content = conversations[0].get("value", "")
            gt_action = conversations[1].get("value", "")
            
            
            missing_images = []
            
            for img_path in image_paths:
                if not os.path.exists(img_path):
                    missing_images.append(img_path)
                    img_not_found += 1
            
            if missing_images:
                print(f"Warning: Sample {sample_idx} has {len(missing_images)} missing images")
                continue

            pred_action = generate_grounding(image_paths, user_content)
            if model_type == "qwen3_vl":
                pred_action = extract_action(pred_action, "odyssey")
            

            outputs.append({
                'sample_id': sample_idx,
                'pred': pred_action,
                'gt': gt_action,
            })

            print(f"response is {pred_action}")
            print()
            
        except Exception as e:
            print(f"Error processing sample {sample_idx}: {e}")
            continue
        
    
   
    print(f"\nEvaluation completed!")
    print(f"Total samples processed: {len(outputs)}")
    print(f"Images not found: {img_not_found}")
    
    
    savefile = json_path
    json.dump(outputs, open(savefile, 'w', encoding='utf-8'), indent=4, ensure_ascii=False)
    

    total_steps = len(outputs)
    format_wrong = 0
    type_correct = 0
    step_correct = 0
    grounding_correct = 0
    num_grounding = 0
    type_text_acc = 0
    type_text_cnt = 0
    type_text_match_cnt = 0
    type_stats = {} 
    for record in outputs:
        try:
            pred_dict = json.loads(preprocess_json_string(record["pred"]))
            gt_dict = json.loads(preprocess_json_string(record["gt"]))
        except json.JSONDecodeError:
            format_wrong += 1
            continue
        
        gt_action_type = gt_dict.get("action_type")
        
        if gt_action_type not in type_stats:
            type_stats[gt_action_type] = {"total": 0, "correct": 0, "accuracy": 0.0}
        
        type_stats[gt_action_type]["total"] += 1
        
        type_match = pred_dict.get("action_type") == gt_action_type
        if type_match:
            type_correct += 1
            type_stats[gt_action_type]["correct"] += 1
        else:
            continue
        
        step_match = True
        grounding_match = None  

        for key in pred_dict:
            if key == "action_type":
                continue
            
            if key not in gt_dict:
                step_match = False
                break
            
            pred_value = pred_dict[key]
            gt_value = gt_dict[key]
            
            if key == "click_point":

                if isinstance(pred_value, list) and isinstance(gt_value, list):

                    distance = math.sqrt((pred_value[0] - gt_value[0])**2 + (pred_value[1] - gt_value[1])**2)
                    if distance <= 140:
                        matching = True
                        grounding_correct += 1  
                    else:
                        matching = False
                    num_grounding += 1  
                    
                    grounding_match = matching
                else:
                    step_match = False
                    break
            elif key == "typed_text":
                if calculate_f1_score(pred_value, gt_value)>0.5:
                    matching = True
                    type_text_match_cnt += 1
                else:
                    matching = False
                type_text_cnt += 1
            else:

                matching = pred_value == gt_value
            
            if not matching:
                step_match = False
                break
        

        if step_match:
            step_correct += 1


    for action_type in type_stats:
        total = type_stats[action_type]["total"]
        correct = type_stats[action_type]["correct"]
        if total > 0:
            type_stats[action_type]["accuracy"] = correct / total


    type_acc = type_correct / (total_steps) if (total_steps) != 0 else 0
    type_text_acc = type_text_match_cnt / type_text_cnt if type_text_cnt > 0 else 0
    step_acc = step_correct / (total_steps) if (total_steps) != 0 else 0
    grounding_acc = grounding_correct / num_grounding if num_grounding != 0 else 0

    results = {
       "total_steps": total_steps,
       "format_wrong":format_wrong,
       "type_acc":type_acc,
       "type_text_acc":type_text_acc,
       "step_acc":step_acc,
       "grounding_acc":grounding_acc
    }

    with open(file_path, 'a', encoding='utf-8') as f:        

        f.write("\n")
        for key, value in results.items():
            line = f"{key}: {value}"
            print(line)  
            f.write(line + "\n")
        
        f.write("\n")

    end_time = time.time()
    time_all = (end_time - start_time) / 60
    with open(file_path, 'a', encoding='utf-8') as f:
        line1 = f"all_time: {time_all} mins"

        print(line1)
        f.write(line1 + "\n")
    
    print("=" * 50)
    print(f"total steps: {total_steps}")
    print(f"format_wrong: {format_wrong}")
    print(f"type_acc: {type_acc:.3f}")
    print(f"type_text_acc: {type_text_acc:.3f}")
    print(f"step_acc: {step_acc:.3f}")
    print(f"grounding_acc: {grounding_acc:.3f}")
    print("=" * 50)

if __name__ == "__main__":
    main()



