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
import ast
from src import action_matching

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


parser.add_argument('--save_path', type=str, default="./output/AITW/Qwen2-VL/4AI_baseline_lora",
                    help='The path where the model will be saved')
parser.add_argument('--model_path', type=str, default="./Qwen2-VL-finetune-code/Models/4AI_baseline_lora",
                    help='The path where the model is loaded from')

parser.add_argument('--his_num', type=int, default=4,
                    help='History length for evaluation')
parser.add_argument('--test_file', type=str,
                    default="./data/aitw/aitw_annots/aitw_data_test.json",
                    help='Path to test dataset file')
parser.add_argument('--imgs_dir', type=str,
                    default="./data/aitw/aitw_images/images",
                    help='Path to AITW screenshots')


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
    "Action space (AITW):\n"
    "- Click an element: {\"action\": \"click\", \"coordinate\": (x, y)}\n"
    "- Type text: {\"action\": \"type\", \"text\": \"text to type\"}\n"
    "- Scroll (swipe) the screen: {\"action\": \"scroll\", \"direction\": \"up|down|left|right\"}\n"
    "- Press back: {\"action\": \"navigate_back\"}\n"
    "- Press home: {\"action\": \"navigate_home\"}\n"
    "- Press enter: {\"action\": \"press_enter\"}\n"
    "- Task complete: {\"action\": \"task_complete\"}\n"
    "- Task impossible: {\"action\": \"task_impossible\"}"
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

def action2step(step_data):
    action_type = step_data["action_type_id"]

    if action_type == 4:
        if step_data["action_type_text"] == 'click':
            touch_point = step_data["touch"]
            lift_point = step_data["lift"]
            action_type_new = 4
            click_point = [int(1000 * (touch_point[0] + lift_point[0]) / 2), int(1000 * (touch_point[1] + lift_point[1]) / 2)]
            click_point = "({},{})".format(click_point[0], click_point[1])
            action = "{{\"action_type\": {}, \"click_point\": {}}}".format(action_type_new, click_point)
        else:
            if step_data["action_type_text"] == 'scroll down':
                action_type_new = 0
            elif step_data["action_type_text"] == 'scroll up':
                action_type_new = 1
            elif step_data["action_type_text"] == 'scroll left':
                action_type_new = 8
            elif step_data["action_type_text"] == 'scroll right':
                action_type_new = 9
            action = "{{\"action_type\": {}}}".format(action_type_new)
    elif action_type == 3:
        typed_text = step_data["type_text"]
        action_type_new = action_type
        action = "{{\"action_type\": {}, \"typed_text\": \"{}\"}}".format(action_type_new, typed_text)
    else:
        action_type_new = action_type
        action = "{{\"action_type\": {}}}".format(action_type_new)

    return action


def process_string(s):

    pattern = r'\((\d+),(\d+)\)'

    def replace(match):
        x = round(float(match.group(1)) / 1000, 2)
        y = round(float(match.group(2)) / 1000, 2)
        return f"({x:.2f},{y:.2f})"

    return re.sub(pattern, replace, s)


def main():

    print(f"Starting AITW evaluation...")
    print(f"Model path: {args.model_path}")
    print(f"Test file: {args.test_file}")
    print(f"History length: {args.his_num}")

    if not os.path.exists(args.test_file):
        raise FileNotFoundError(f"Test file not found: {args.test_file}")

    aitw_test = json.load(open(args.test_file, 'r'))

    score_average = 0
    all_save_results = []

    for task, episodes in aitw_test.items():

        corr_action = 0
        corr_type = 0
        num_text = 0
        corr_text = 0
        num_scroll = 0
        corr_scroll = 0
        num_click = 0
        corr_click = 0
        num_both_click = 0
        corr_both_click = 0
        num_wrong_format = 0
        num = 0

        with open(file_path, 'a', encoding='utf-8') as f:
            line1 = f"Task: {task}"
            line2 = f"sample num: {len(episodes)}"
            print(line1)
            print(line2)
            f.write(line1 + "\n")
            f.write(line2 + "\n")

        for j, episode in tqdm(enumerate(episodes)):
            previous_actions = []
            previous_imgs = []
            for step in episode:
                step_json = {'task': task, 'episode': step['ep_id'], 'correct': 'no'}

                img_filename = step["img_filename"] + '.png'
                img_path = os.path.join(args.imgs_dir, img_filename)
                if not os.path.exists(img_path):
                    print('image not found')
                    continue

                goal = step["goal"]
                prompt = PROMPT_ORIGIN.format(goal)

                cur_step_idx = len(previous_imgs[-args.his_num:])
                cur_all_imgs = []
                for i, action in enumerate(previous_actions[-args.his_num:]):
                    prompt += 'Image_' + str(i) + ":<image>\n"
                    prompt += 'Step_' + str(i) + ': ' + action + " .\n"
                    cur_all_imgs.append(previous_imgs[-args.his_num:][i])

                prompt += 'Image_' + str(cur_step_idx) + ":<image>\n"
                cur_all_imgs.append(img_path)
                action_step = action2step(step)

                previous_actions.append(action_step)
                previous_imgs.append(img_path)

                action_ref = action_matching.action_2_format(step)

                response = generate_grounding(cur_all_imgs, prompt)
                if model_type == "qwen3_vl":
                    response = extract_action(response, "aitw")
                response = process_string(response)
                num += 1

                try:
                    print(f"response is {response}")
                    print()
                    action_pred = action_matching.pred_2_format(ast.literal_eval(response))
                    annot_position = np.array(
                        [step["annot_position"][i:i + 4] for i in range(0, len(step["annot_position"]), 4)])
                    check_match = action_matching.check_actions_match(action_pred["touch_point"], action_pred["lift_point"],
                                                                      action_pred["action_type"], action_ref["touch_point"],
                                                                      action_ref["lift_point"], action_ref["action_type"],
                                                                      annot_position)

                    if check_match == True:
                        corr_action += 1
                        match_label = 1
                        step_json['correct'] = 'yes'
                    else:
                        match_label = 0

                    if action_pred["action_type"] == action_ref["action_type"]:
                        corr_type += 1

                    if action_ref["action_type"] == 3:
                        num_text += 1
                        if (action_pred["typed_text"] == action_ref["typed_text"]) or (
                                action_pred["typed_text"] in action_ref["typed_text"]) or (
                                action_ref["typed_text"] in action_pred["typed_text"]):
                            corr_text += 1

                    if action_ref["action_type"] == 4:
                        if action_matching.is_tap_action(action_ref["touch_point"], action_ref["lift_point"]):
                            num_click += 1
                            if match_label:
                                corr_click += 1
                        else:
                            num_scroll += 1
                            if match_label:
                                corr_scroll += 1
                        if (action_pred["action_type"] == 4) and action_matching.is_tap_action(action_ref["touch_point"],
                                                                                               action_ref["lift_point"]) and action_matching.is_tap_action(
                                action_pred["touch_point"], action_pred["lift_point"]):
                            num_both_click += 1
                            if match_label:
                                corr_both_click += 1

                except:
                    num_wrong_format += 1

                all_save_results.append(step_json)

        score_average += corr_action / max(num, 1)

        results = {
            "Action Acc": corr_action / max(num, 1),
            "Type Acc": corr_type / max(num, 1),
            "Text Acc": corr_text / max(num_text, 1),
            "Click Acc": corr_click / max(num_click, 1),
            "Scroll Acc": corr_scroll / max(num_scroll, 1),
            "Both Click Acc": corr_both_click / max(num_both_click, 1),
            "Num Both Click": num_both_click,
            "Num wrong format": num_wrong_format
        }

        with open(file_path, 'a', encoding='utf-8') as f:
            for key, value in results.items():
                line = f"{key}: {value}"
                print(line)
                f.write(line + "\n")
            f.write("\n")

    end_time = time.time()
    time_all = (end_time - start_time) / 60
    with open(file_path, 'a', encoding='utf-8') as f:
        line1 = f"all_time: {time_all} mins"
        line2 = f"Average score: {score_average / len(aitw_test)}"
        print(line1)
        print(line2)
        f.write(line1 + "\n")
        f.write(line2 + "\n")

    write_json(all_save_results, json_path)


if __name__ == "__main__":
    main()
