#!/usr/bin/env python3
"""
OFT (Orthogonal Finetuning) of Qwen2.5-0.5B on SST-2 Sentiment Classification

This script demonstrates parameter-efficient finetuning using OFT from the
HuggingFace PEFT library. It trains, evaluates, and generates loss curves.
"""

import os
import json
import time
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from peft import OFTConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score, f1_score

# ─── Configuration ───────────────────────────────────────────────
MODEL_NAME = "Qwen/Qwen2.5-0.5B"
NUM_LABELS = 2
MAX_LENGTH = 128
TRAIN_SUBSET = 2000
BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 2  # effective batch size = 16
NUM_EPOCHS = 3
LEARNING_RATE = 1e-4
OFT_BLOCK_SIZE = 16
SEED = 42
OUTPUT_DIR = "./results"

# Device selection
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"


# ─── 1. Load and Preprocess Dataset ─────────────────────────────
def load_and_preprocess():
    print("Loading SST-2 dataset...")
    dataset = load_dataset("glue", "sst2")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_fn(examples):
        return tokenizer(
            examples["sentence"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )

    dataset = dataset.map(tokenize_fn, batched=True)
    dataset = dataset.rename_column("label", "labels")
    dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    train_ds = dataset["train"].shuffle(seed=SEED).select(range(TRAIN_SUBSET))
    eval_ds = dataset["validation"]
    return train_ds, eval_ds, tokenizer


# ─── 2. Compute Metrics ─────────────────────────────────────────
def compute_metrics(eval_pred):
    preds = np.argmax(eval_pred.predictions, axis=-1)
    labels = eval_pred.label_ids
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="binary")
    return {"accuracy": acc, "f1": f1}


# ─── 3. Evaluate Baseline ───────────────────────────────────────
def evaluate_baseline(model, tokenizer, eval_ds):
    """Evaluate the pretrained model BEFORE OFT finetuning."""
    print("Evaluating baseline (before finetuning)...")
    args = TrainingArguments(
        output_dir="./tmp_eval",
        per_device_eval_batch_size=BATCH_SIZE,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )
    results = trainer.evaluate(eval_dataset=eval_ds)
    acc = results["eval_accuracy"]
    f1 = results["eval_f1"]
    print(f"  Baseline - Accuracy: {acc:.4f}, F1: {f1:.4f}")
    return {"accuracy": acc, "f1": f1}


# ─── 4. Apply OFT ───────────────────────────────────────────────
def apply_oft(model):
    """Wrap the model with OFT adapters."""
    oft_config = OFTConfig(
        r=16,
        oft_block_size=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        modules_to_save=["score"],
        task_type=TaskType.SEQ_CLS,
        bias="none",
        init_weights=True,
    )
    peft_model = get_peft_model(model, oft_config)
    peft_model.print_trainable_parameters()
    return peft_model


# ─── 5. Train ───────────────────────────────────────────────────
def train(model, train_ds, eval_ds, tokenizer):
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=10,
        logging_dir=f"{OUTPUT_DIR}/logs",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        seed=SEED,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )

    train_result = trainer.train()
    return trainer, train_result


# ─── 6. Plot Loss Curves ────────────────────────────────────────
def plot_loss_curves(trainer):
    logs = trainer.state.log_history
    train_steps = [x["step"] for x in logs if "loss" in x]
    train_losses = [x["loss"] for x in logs if "loss" in x]
    eval_steps = [x["step"] for x in logs if "eval_loss" in x]
    eval_losses = [x["eval_loss"] for x in logs if "eval_loss" in x]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Training loss
    ax1.plot(train_steps, train_losses, "b-o", markersize=3, label="Training Loss")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training Loss Curve")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Eval loss + accuracy
    if eval_steps:
        ax2.plot(eval_steps, eval_losses, "r-s", markersize=6, label="Validation Loss")
        eval_accs = [x["eval_accuracy"] for x in logs if "eval_accuracy" in x]
        if eval_accs:
            ax2_twin = ax2.twinx()
            ax2_twin.plot(eval_steps, eval_accs, "g-^", markersize=6, label="Val Accuracy")
            ax2_twin.set_ylabel("Accuracy", color="green")
            ax2_twin.legend(loc="center right")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Loss")
    ax2.set_title("Validation Loss & Accuracy")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/loss_curves.png", dpi=150)
    plt.close()
    print(f"Loss curves saved to {OUTPUT_DIR}/loss_curves.png")


# ─── 7. Main ────────────────────────────────────────────────────
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Device: {DEVICE}")
    print(f"PyTorch: {torch.__version__}")
    print("=" * 60)

    # Load data
    train_ds, eval_ds, tokenizer = load_and_preprocess()
    print(f"Train samples: {len(train_ds)}, Eval samples: {len(eval_ds)}")

    # Load base model
    print(f"\nLoading model: {MODEL_NAME}...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        dtype=torch.float32,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    # Baseline evaluation
    baseline_results = evaluate_baseline(model, tokenizer, eval_ds)

    # Apply OFT
    print("\nApplying OFT...")
    model = apply_oft(model)

    # Train
    print("\nStarting training...")
    start_time = time.time()
    trainer, train_result = train(model, train_ds, eval_ds, tokenizer)
    elapsed = time.time() - start_time
    print(f"\nTraining completed in {elapsed / 60:.1f} minutes")

    # Final evaluation
    print("\nFinal evaluation...")
    finetuned_results = trainer.evaluate()

    # Results summary
    results_summary = {
        "model": MODEL_NAME,
        "method": "OFT",
        "task": "SST-2 (sentiment classification)",
        "oft_config": {
            "r": 16,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        },
        "training": {
            "train_samples": TRAIN_SUBSET,
            "epochs": NUM_EPOCHS,
            "batch_size": BATCH_SIZE,
            "gradient_accumulation": GRADIENT_ACCUMULATION,
            "learning_rate": LEARNING_RATE,
        },
        "baseline": baseline_results,
        "finetuned": {
            "accuracy": finetuned_results["eval_accuracy"],
            "f1": finetuned_results["eval_f1"],
            "eval_loss": finetuned_results["eval_loss"],
        },
        "training_time_minutes": round(elapsed / 60, 1),
        "device": DEVICE,
    }

    with open(f"{OUTPUT_DIR}/results.json", "w") as f:
        json.dump(results_summary, f, indent=2)

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Baseline  - Accuracy: {baseline_results['accuracy']:.4f}, F1: {baseline_results['f1']:.4f}")
    print(f"Finetuned - Accuracy: {finetuned_results['eval_accuracy']:.4f}, F1: {finetuned_results['eval_f1']:.4f}")
    improvement = finetuned_results["eval_accuracy"] - baseline_results["accuracy"]
    print(f"Improvement: +{improvement:.4f} accuracy")
    print(f"Training time: {elapsed / 60:.1f} min on {DEVICE}")
    print("=" * 60)

    # Plot
    plot_loss_curves(trainer)

    # Save model
    trainer.save_model(f"{OUTPUT_DIR}/oft_model")
    print(f"Model saved to {OUTPUT_DIR}/oft_model")

    # Cleanup tmp eval dir
    import shutil
    if os.path.exists("./tmp_eval"):
        shutil.rmtree("./tmp_eval")


if __name__ == "__main__":
    main()
