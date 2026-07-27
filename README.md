# GUIPruner

**GUIPruner** is a training-free visual token pruning framework for GUI agents built on top of vision-language models (Qwen2-VL / Qwen2.5-VL). Multi-step GUI navigation feeds the model a long history of screenshots plus a high-resolution current screenshot, which produces a large number of visual tokens and makes inference expensive. GUIPruner reduces this cost from two complementary angles:

- **Spatial pruning (current screenshot).** A lightweight, detector-based module (`UIElementDetector`) locates candidate UI elements and produces dense patch-level labels. Patches that fall on interactive UI regions are kept, while background patches are pruned or down-weighted, so the model focuses its budget on actionable areas.
- **Temporal-aware resizing (history screenshots).** The `TAR` (Temporal-Aware Resize) module allocates a token budget across historical screenshots according to their recency — older frames are compressed more aggressively and recent frames retain more detail — while preserving each image's aspect ratio and patch alignment.

Together these keep task-relevant information while substantially cutting the visual-token count.

---

## Contents

- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Data Processing](#data-processing)
- [Training](#training)
- [Inference / Evaluation](#inference--evaluation)

---

## Installation

```bash
conda create -n GUIPruner python=3.10
conda activate GUIPruner

pip install torch==2.9.0 torchvision==0.24.0
pip install -r requirements.txt
```

> `flash-attn` is used for the Qwen2-VL path. If your environment does not support FlashAttention, install a compatible build or disable it via the corresponding flags.

---

## Dataset Preparation

We evaluate on the **GUI-Odyssey** benchmark.

- **Download:** [OpenGVLab/GUI-Odyssey](https://huggingface.co/datasets/OpenGVLab/GUI-Odyssey)

After downloading, organize the dataset under `./data/GUIOdyssey` as follows:

```
data/
└── GUIOdyssey/
    ├── screenshots/
    │   └── images/
    │       └── screenshots/        # all screenshot images
    ├── annotations/                # per-episode annotation .json files
    └── splits/
        └── random_split.json       # official train/test split
```

You will also need the base VLM weights, placed under `./data/models`:

```
data/
└── models/
    ├── Qwen2-VL-2B-Instruct/
    └── Qwen2.5-VL-7B-Instruct/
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

- `data/data_process/guiodyssey_standard_train_high_format.json`
- `data/data_process/guiodyssey_standard_test_high_format.json`

Each sample contains the instruction, the history of previous actions, up to `his_len` history screenshots, and the current screenshot, together with the ground-truth next action.

---

## Training

We fine-tune the base VLM with LoRA and then merge the adapter into the base weights. The provided script covers both Qwen2-VL-2B and Qwen2.5-VL-7B:

```bash
bash scripts/finetune_odyssey.sh
```

The script performs, for each model:

1. LoRA fine-tuning with DeepSpeed ZeRO-2 (`src/training/train_resize.py`).
2. Adapter merging into the base model (`src/merge_lora_weights.py`).

Adjust `--include localhost:0,1,2,3`, batch size, and paths inside the script to match your hardware.

---

## Inference / Evaluation

Evaluate on GUI-Odyssey with our pruning enabled:

```bash
python Odyssey_eval.py 
```

The script reports, and writes to `--save_path`:

- `type_acc` — action-type accuracy
- `type_text_acc` — typed-text F1-based accuracy
- `step_acc` — full-step (exact action) accuracy
- `grounding_acc` — click-point grounding accuracy (within-distance match)

Set `--way ours` to run GUIPruner; other values disable pruning for baseline comparison.

---

## Notes

- The full code, configs, and released checkpoints will be made available after the paper is accepted.
