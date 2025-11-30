# PanelDiff: Character-Consistent Line Art Generation

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Manager](https://img.shields.io/badge/uv-managed-purple.svg)](https://github.com/astral-sh/uv)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **Semantic Line Diffusion: Character-Consistent Line Art Generation from Text-Annotated Storyboards**
> *Unofficial PyTorch Implementation based on CVPR Submission*

[**PanelDiff**] represents a novel framework for automating the "Conti-to-Line Art" workflow in webtoon production. Unlike standard image-to-image models, PanelDiff explicitly models **character identity consistency** across sequential panels using a **Unified Memory Bank** and a **Panel-Aware Diffusion Transformer (DiT)**.

---

## 🚀 Key Features

* **Multi-Reference Conditioning**: Encodes multiple artist-provided character sheets to form a robust "canonical" identity representation, allowing the model to handle ambiguous storyboard sketches.
* **Unified Memory Bank**: Maintains a persistent memory state that stores both static (reference) features and dynamic (recently generated) features, preventing identity drift over long episodes.
* **Similarity Interpreter**: A specialized attention module that dynamically retrieves relevant memory entries based on the current panel's semantic and structural context.
* **Panel-Aware DiT**: A Transformer-based diffusion backbone that integrates visual tokens (Conti), linguistic tokens (Text), and memory-retrieved identity tokens via cross-attention.

---

## 📂 Project Structure & Code Explanation

This repository is modularized to ensure scalability and readability. Below is a detailed breakdown of the source code corresponding to the paper's sections.

```text
paneldiff/
├── configs/
│   └── default_config.yaml       # Hyperparameters for training, model architecture, and memory settings.
├── data/
│   └── webtoon_dataset.py        # Custom Dataset loader. Handles multi-character metadata, 
│                                 # static reference loading, and image normalization.
├── src/
│   ├── models/                   # Core Neural Network Architectures
│   │   ├── encoders.py           # Implements Section 5.1:
│   │   │                         # - ContiEncoder: Lightweight ViT for storyboard structure.
│   │   │                         # - TextEncoder: Transformer for character labels/descriptions.
│   │   │                         # - LineArtEncoder: CNN-ViT Hybrid for identity feature extraction.
│   │   ├── memory.py             # Implements Section 5.2:
│   │   │                         # - MemoryBank: Manages Static (Reference) and Dynamic (History) entries.
│   │   │                         # - SimilarityInterpreter: Computes attention scores with temporal recency decay.
│   │   ├── dit.py                # Implements Section 5.3:
│   │   │                         # - PanelAwareDiT: The main diffusion backbone using Adaptive LayerNorm.
│   │   └── paneldiff.py          # Implements Section 5.4:
│   │                             # - PanelDiffModel: The wrapper class that integrates all encoders,
│   │                             #   memory retrieval logic, and the diffusion generator.
│   ├── modules/                  # Reusable Building Blocks
│   │   ├── layers.py             # Basic components: PatchEmbed, TransformerBlock, MLP.
│   │   └── vae.py                # Implements Section 2.7: Lightweight VAE Decoder for latent-to-pixel reconstruction.
│   └── utils/
│       ├── losses.py             # Implements Section 2.8:
│       │                         # - Diffusion Loss, Identity Contrastive Loss, Temporal Consistency Loss.
│       └── metrics.py            # Evaluation metrics: MS-SSIM, Identity Drift, Confusion Rate.
├── train.py                      # Main training script using HuggingFace Accelerate.
└── inference.py                  # Inference script for generating line art from new storyboards.
````

-----

## 🛠️ Installation

This project utilizes **[uv](https://github.com/astral-sh/uv)** for extremely fast dependency management.

1.  **Clone the repository:**

    ```bash
    git clone [https://github.com/YOUR_USERNAME/paneldiff-implementation.git](https://github.com/YOUR_USERNAME/paneldiff-implementation.git)
    cd paneldiff-implementation
    ```

2.  **Install dependencies:**

    ```bash
    # This command creates a virtual environment and installs all required packages
    uv sync
    ```

-----

## 📊 Data Preparation

To train the model, you need a paired dataset of **Conti (Storyboard)** and **Line Art**, along with character reference images. The directory structure should look like this:

```text
dataset/
├── images/
│   ├── conti_001.png      # Input Storyboard
│   ├── line_001.png       # Ground Truth Line Art
│   ├── char_ref_01.png    # Character Reference Sheet
│   └── ...
└── metadata.json          # Dataset Annotations
```

### Metadata Format (`metadata.json`)

The dataset loader expects a JSON file containing panel information and character metadata:

```json
[
  {
    "panel_index": 0,
    "conti_file": "conti_001.png",
    "line_file": "line_001.png",
    "split": "train",
    "characters": [
      {
        "id": 101,
        "text": "A young man with glasses looking surprised",
        "refs": ["char_ref_01.png", "char_ref_02.png"],
        "bbox": [0.1, 0.1, 0.5, 0.9]
      }
    ]
  }
]
```

-----

## 🏃‍♂️ Usage

### 1\. Training

To train the PanelDiff model from scratch, execute the `train.py` script. The script automatically handles distributed training and mixed precision via `accelerate`.

```bash
uv run train.py --config configs/default_config.yaml
```

**Training Artifacts:**

  * Checkpoints are saved in the `checkpoints/` directory.
  * Logs (Loss, LR) are saved in the `logs/` directory and can be viewed via TensorBoard.

### 2\. Inference (Generation)

To generate a line art image from a single conti sketch using a trained model:

```bash
uv run inference.py \
    --checkpoint checkpoints/epoch_50/pytorch_model.bin \
    --conti_path assets/test_conti.png \
    --ref_path assets/character_sheet.png \
    --text "A smiling hero standing in the rain" \
    --output_dir results/ \
    --num_inference_steps 50
```

-----

## ⚙️ Configuration

You can customize the model architecture and training hyperparameters in `configs/default_config.yaml`.

| Section | Parameter | Description | Default |
| :--- | :--- | :--- | :--- |
| **Model** | `dit_backbone.depth` | Number of transformer blocks in DiT (XL/2 config). | 24 |
| | `memory_bank.max_dynamic_size` | Maximum number of dynamic history entries per character. | 32 |
| | `memory_bank.lambda_time` | Decay factor for the temporal recency kernel. | 5.0 |
| **Training** | `losses.lambda_id` | Weight for Identity Contrastive Loss. | 1.0 |
| | `losses.lambda_cons` | Weight for Temporal Consistency Loss. | 0.5 |
| | `mixed_precision` | Precision mode ('no', 'fp16', 'bf16'). | 'fp16' |

-----

## Weight

You can download the pre-trained weight via [HuggingFace](https://huggingface.co/KyungsuLee/Sketch-to-Line-Art/tree/main)

-----

## Dataset Samples

You can download the pre-trained weight via [HuggingFace](https://huggingface.co/datasets/KyungsuLee/SemanticDiffusion-for-Line-Art-dataset).

For more datasets, please email (ksl@jbnu.ac.kr)

-----

## 🤝 Acknowledgements

This code is an unofficial implementation based on the research paper *"Semantic Line Diffusion: Character-Consistent Line Art Generation from Text-Annotated Storyboards"* (CVPR Submission).

-----

## 📜 License

This project is licensed under the MIT License. 
