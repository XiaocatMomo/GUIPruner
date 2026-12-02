import os, json
import argparse
from tqdm import tqdm


DATA_DIR = "./data/aitw"
pic_base = os.path.join(DATA_DIR, 'aitw_images/images')
anno_base = os.path.join(DATA_DIR, 'aitw_annots')
output_dir = "./data/data_process"


PROMPT_ORIGIN = "Please generate the next move according to the instruction, previous actions, previous ui screenshot and current ui screenshot. Instruction: {}.\n"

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

def build_train_dataset(his_len=4):

    os.makedirs(output_dir, exist_ok=True)

    aitw_train = json.load(open(os.path.join(anno_base, 'aitw_data_train.json'), 'r'))
    aitw_train = aitw_train["general"] + aitw_train["single"] + aitw_train["webshopping"] + \
                 aitw_train["install"] + aitw_train["googleapps"]

    train_data = []
    for episode in tqdm(aitw_train):

        previous_actions = []
        previous_imgs = []

        for step in episode:
            img_path = os.path.join(pic_base, step["img_filename"] + '.png')
            if not os.path.exists(img_path):
                print('image not found')
                continue

            prompt = PROMPT_ORIGIN.format(step["goal"])

            cur_step_idx = len(previous_imgs[-his_len:])
            cur_all_imgs = []
            for i, action in enumerate(previous_actions[-his_len:]):
                prompt += 'Image_' + str(i) + ":<image>\n\n"
                prompt += 'Step_' + str(i) + ':' + action + " .\n"
                cur_all_imgs.append(previous_imgs[-his_len:][i])

            action_step = action2step(step)
            previous_actions.append(action_step)
            previous_imgs.append(img_path)

            conversations = []
            conv_user = {"value": "", "from": "human"}
            conv_user["value"] += prompt
            conv_user["value"] += 'Image_' + str(cur_step_idx) + ":<image>\n\n"
            conv_ai = {"value": str(action_step), "from": "assistant"}
            conversations.append(conv_user)
            conversations.append(conv_ai)
            cur_all_imgs.append(img_path)

            train_data.append({"conversations": conversations, "image": cur_all_imgs})

    train_output_path = os.path.join(output_dir, "aitw_train_llavaformat.json")
    with open(train_output_path, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, indent=None, separators=(',', ':'), ensure_ascii=False)

    print(f"\nTrain dataset saved: {train_output_path}")
    print(f"Train samples: {len(train_data)}")

    return train_data

def main(args):

    print(f"Starting data processing, history length: {args.his_len}")

    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"Data directory does not exist: {DATA_DIR}")

    build_train_dataset(args.his_len)

    print("Data processing completed!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process AITW dataset")
    parser.add_argument('--his_len', type=int, default=4, help='History length')
    args = parser.parse_args()

    main(args)
