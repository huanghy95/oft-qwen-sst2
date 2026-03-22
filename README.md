# OFT Finetuning of Qwen2.5-0.5B for Sentiment Classification

## Overview

This project applies **Orthogonal Finetuning (OFT)** using the HuggingFace PEFT library to finetune **Qwen2.5-0.5B** on the **SST-2** binary sentiment classification task.

OFT is a parameter-efficient finetuning method that constrains weight updates to orthogonal transformations, preserving the pretrained model's hyperspherical energy and improving training stability compared to additive methods like LoRA.

## Method

- **Base Model**: [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) (494M parameters)
- **PEFT Method**: OFT (Orthogonal Finetuning) via `peft.OFTConfig`
- **Target Modules**: `q_proj`, `k_proj`, `v_proj`, `o_proj` (attention layers)
- **Task**: SST-2 Sentiment Classification (binary: positive/negative)
- **Training Data**: 2,000 samples from SST-2 training set
- **Evaluation Data**: 872 samples (full SST-2 validation set)

## Requirements

- Python 3.11+
- PyTorch (with MPS or CPU backend)
- See `requirements.txt` for full dependencies

## Setup

```bash
conda create -n oft python=3.11 -y
conda activate oft
pip install -r requirements.txt
```

## Usage

```bash
# Run training, evaluation, and generate loss curves
PYTORCH_ENABLE_MPS_FALLBACK=1 python train_oft_sst2.py
```

Results will be saved to the `results/` directory:
- `results/loss_curves.png` — Training and validation loss curves
- `results/results.json` — Metrics summary (baseline vs. finetuned)

## Results

| Metric   | Baseline (Before OFT) | After OFT Finetuning |
|----------|----------------------|----------------------|
| Accuracy | ~50%                 | ~88%                 |
| F1 Score | ~4%                  | ~88%                 |

> Baseline accuracy is ~50% because the classification head is randomly initialized on top of the pretrained causal LM.

## Training Configuration

| Parameter              | Value                           |
|------------------------|---------------------------------|
| OFT rank (r)           | 16                              |
| Learning rate          | 1e-4                            |
| Batch size (effective) | 16 (8 × 2 gradient accumulation)|
| Epochs                 | 3                               |
| Max sequence length    | 128                             |
| Optimizer              | AdamW (weight_decay=0.01)       |

## Project Structure

```
.
├── train_oft_sst2.py    # Main training script (train + eval + plot)
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── report.pdf           # 3-page project report
├── .gitignore           # Git ignore rules
└── results/
    ├── loss_curves.png  # Training/validation loss curves
    └── results.json     # Metrics summary
```

## Hardware

Tested on Apple M4 Pro MacBook Pro (24GB RAM) using MPS (Metal Performance Shaders) backend.

## References

- Qiu et al., "Controlling Text-to-Image Diffusion by Orthogonal Finetuning", NeurIPS 2023
- [HuggingFace PEFT OFT Documentation](https://huggingface.co/docs/peft/main/en/conceptual_guides/oft)
