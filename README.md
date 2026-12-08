# GUIPruner

**GUIPruner** is a training-free visual token pruning framework for GUI agents built on top of vision-language models. Multi-step GUI navigation feeds the model a long history of screenshots plus a high-resolution current screenshot, which produces a large number of visual tokens and makes inference expensive. GUIPruner reduces this cost from two complementary angles:

- **Spatial pruning (current screenshot).** A lightweight, detector-based module (`UIElementDetector`) locates candidate UI elements and produces dense patch-level labels. Patches that fall on interactive UI regions are kept, while background patches are pruned or down-weighted, so the model focuses its budget on actionable areas.
- **Temporal-aware resizing (history screenshots).** The `TAR` (Temporal-Aware Resize) module allocates a token budget across historical screenshots according to their recency — older frames are compressed more aggressively and recent frames retain more detail — while preserving each image's aspect ratio and patch alignment.

Together these keep task-relevant information while substantially cutting the visual-token count.

---

## Contents

- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Data Processing](#data-processing)
- [Fine-tuning](#fine-tuning)
- [Inference / Evaluation](#inference--evaluation)
- [GUI-Owl-1.5 (Qwen3-VL)](#gui-owl-15-qwen3-vl)
- [Visualizations](#visualizations)
- [Acknowledgements](#acknowledgements)

---

## Installation

```bash
conda create -n GUIPruner python=3.10
conda activate GUIPruner

pip install torch==2.9.0 torchvision==0.24.0
pip install -r requirements.txt
```

The model files depend on the transformers version:

| Backbone | Model file | transformers |
|---|---|---|
| Qwen2-VL-2B | `src/model_file/qwen2_vl/qwen2vl_ours.py` | `4.45.0` |
| Qwen2.5-VL-7B | `src/model_file/qwen2_5_vl/qwen2_5vl_ours.py` | `4.54.0` (default in `requirements.txt`) |
| GUI-Owl-1.5 (Qwen3-VL) | `src/model_file/qwen3_vl/qwen3vl_ours.py` | `4.57.1` |

For Qwen2-VL, use a separate environment with `pip install transformers==4.45.0`.


---

## Dataset Preparation

We evaluate on the **GUI-Odyssey** and **AITW** benchmarks.

### GUI-Odyssey

- **Download:** [OpenGVLab/GUI-Odyssey](https://huggingface.co/datasets/OpenGVLab/GUI-Odyssey)

After downloading, organize the dataset under `./data/GUIOdyssey` as follows:

```
data/
└── GUIOdyssey/
    ├── screenshots/
    │   └── images/
    │       └── screenshots/        # all screenshot images
    └── annotations/                # per-episode annotation .json files

```

### AITW

- **Screenshots:** [aitw_images](https://box.nju.edu.cn/f/96ba5115bae24eaaa44e/)
- **Annotations (train/val/test):** [aitw_annots](https://box.nju.edu.cn/f/1245c74fc09b4565a235/)

Unzip both under `./data/aitw` as follows:

```
data/
└── aitw/
    ├── aitw_images/
    │   └── images/                 # general / googleapps / install / single / webshopping
    └── aitw_annots/
        ├── aitw_data_train.json
        ├── aitw_data_val.json
        └── aitw_data_test.json
```

### Models

You will also need the base VLM weights, placed under `./data/models`:

```
data/
└── models/
    ├── Qwen2-VL-2B-Instruct/
    ├── Qwen2.5-VL-7B-Instruct/
    ├── GUI-Owl-1.5-2B-Instruct/    # optional, see GUI-Owl-1.5 section
    └── GUI-Owl-1.5-8B-Instruct/    # optional, see GUI-Owl-1.5 section
```

---

## Data Processing

Convert the raw GUI-Odyssey annotations into the training/test format used by our scripts:

```bash
python data/data_process/GUIOdssey_process.py \
    --his_len 4 \
    --level high \
    --type standard
```

This produces:

- `data/data_process/guiodyssey_standard_train_high_llavaformat.json`
- `data/data_process/guiodyssey_standard_test_high_llavaformat.json`

Each sample contains the instruction, the history of previous actions, up to `his_len` history screenshots, and the current screenshot, together with the ground-truth next action.

Convert the AITW training annotations into the same format:

```bash
python data/data_process/aitw_process.py --his_len 4
```

This produces `data/data_process/aitw_train_llavaformat.json`. The AITW test set is read directly from `data/aitw/aitw_annots/aitw_data_test.json` by `aitw_eval.py`.

---

## Fine-tuning

The Qwen2-VL / Qwen2.5-VL backbones are adapted to each dataset with LoRA (the pruning itself is training-free; GUI-Owl-1.5 is used without fine-tuning). Train and merge the LoRA weights with:

```bash
bash scripts/finetune_odyssey.sh   # GUI-Odyssey
bash scripts/finetune_aitw.sh      # AITW
```

---


## Inference / Evaluation

Evaluate on GUI-Odyssey with our pruning enabled:

```bash
python Odyssey_eval.py 
```

Evaluate on AITW with our pruning enabled:

```bash
python aitw_eval.py \
    --model_path ./Qwen2-VL-finetune-code/Models/4AI_baseline_lora \
    --history_retention_ratio 0.1 \
    --current_retention_ratio 0.75
```

`aitw_eval.py` reports the action accuracy of each AITW subset (General / Install / GoogleApps / Single / WebShopping) and their average (`Average score`).

The script reports, and writes to `--save_path`:

- `type_acc` — action-type accuracy
- `type_text_acc` — typed-text F1-based accuracy
- `step_acc` — full-step (exact action) accuracy
- `grounding_acc` — click-point grounding accuracy (within-distance match)



---

## GUI-Owl-1.5 (Qwen3-VL)

GUIPruner also works out of the box (no fine-tuning) on the native GUI agent **GUI-Owl-1.5**, which is built on Qwen3-VL. The Qwen3-VL implementation is in `src/model_file/qwen3_vl/qwen3vl_ours.py` and is selected automatically by both evaluation scripts when the checkpoint is a Qwen3-VL model.

1. Install a transformers version with Qwen3-VL support:

```bash
pip install transformers==4.57.1
```

2. Download the official weights into `./data/models`:

- [mPLUG/GUI-Owl-1.5-2B-Instruct](https://huggingface.co/mPLUG/GUI-Owl-1.5-2B-Instruct)
- [mPLUG/GUI-Owl-1.5-8B-Instruct](https://huggingface.co/mPLUG/GUI-Owl-1.5-8B-Instruct)

3. Run the evaluation directly with the downloaded checkpoint:

```bash
python aitw_eval.py \
    --model_path ./data/models/GUI-Owl-1.5-8B-Instruct \
    --save_path ./output/AITW/GUI-Owl-1.5-8B \
    --history_retention_ratio 0.1 \
    --current_retention_ratio 0.75

python Odyssey_eval.py \
    --model_path ./data/models/GUI-Owl-1.5-8B-Instruct \
    --save_path ./output/GUIOdyssey/GUI-Owl-1.5-8B \
    --history_retention_ratio 0.1 \
    --current_retention_ratio 0.75
```

For GUI-Owl-1.5, a system prompt describing the action space is added and the model's semantic action (e.g. `click`, `scroll`) is mapped back to the dataset's action format by `src/qwen3vl_action_parse.py` before scoring.

---

## Visualizations

The visualizations shown in the paper are provided in [`assets/`](assets).

---

## Acknowledgements

We thank the authors of the models, datasets, and codebases used in this project for making their work available.
