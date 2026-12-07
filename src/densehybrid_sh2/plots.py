"""Training-curve plots written from the JSON log produced by `train`."""

import os

import matplotlib.pyplot as plt

from .config import ModelConfig

def plot_training_curves(log, cfg):

    tokens_per_step= cfg.batch_size * cfg.max_seq_len * cfg.grad_accum_steps
    total_train_tokens= log["total_train_tokens"]
    epochs= [s * tokens_per_step / total_train_tokens for s in log["steps"]]

    val_steps= list(range(cfg.eval_every, cfg.num_steps + 1, cfg.eval_every))
    val_steps= val_steps[:len(log["val_loss"])]
    val_epochs= [s * tokens_per_step / total_train_tokens for s in val_steps]

    fig, axes= plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(f"{log['experiment']} — training curves", fontsize=13)

    # 1. training loss vs step
    axes[0,0].plot(log["steps"], log["train_loss"], color="#2a78d6", linewidth=2)
    axes[0,0].set(title="Training loss vs step", xlabel="Training step", ylabel="Loss")
    axes[0,0].grid(True, alpha=0.3)

    # 2. validation loss vs step
    if val_steps:
        axes[0,1].plot(val_steps, log["val_loss"], color="#e07b20", linewidth=2, marker="s", markersize=8)
    axes[0,1].set(title="Validation loss vs step", xlabel="Training step", ylabel="Loss")
    axes[0,1].grid(True, alpha=0.3)

    # 3. learning rate vs step
    axes[0,2].plot(log["steps"], log["learning_rate"], color="#534AB7", linewidth=2)
    axes[0,2].axvline(cfg.warmup_steps, color="gray", linestyle=":", label=f"warmup end")
    axes[0,2].set(title="Learning rate vs step", xlabel="Training step", ylabel="Learning rate")
    axes[0,2].legend(); axes[0,2].grid(True, alpha=0.3)

    # 4. gradient norm vs step
    axes[1,0].plot(log["steps"], log["grad_norm"], color="#e34948", linewidth=1.8, alpha=0.85)
    axes[1,0].axhline(cfg.grad_clip, color="gray", linestyle="--", label=f"clip={cfg.grad_clip}")
    axes[1,0].set(title="Gradient norm vs step", xlabel="Training step", ylabel="L2 norm")
    axes[1,0].legend(); axes[1,0].grid(True, alpha=0.3)

    # 5. train vs validation loss
    axes[1,1].plot(log["steps"], log["train_loss"], color="#2a78d6", linewidth=2, label="train")
    if val_steps:
        axes[1,1].plot(val_steps, log["val_loss"], color="#e07b20", linewidth=2,
                       marker="s", markersize=8, linestyle="--", label="val")
    axes[1,1].set(title="Train vs validation loss", xlabel="Training step", ylabel="Loss")
    axes[1,1].legend(); axes[1,1].grid(True, alpha=0.3)

    # 6. loss vs epoch
    axes[1,2].plot(epochs, log["train_loss"], color="#2a78d6", linewidth=2, label="train")
    if val_epochs:
        axes[1,2].plot(val_epochs, log["val_loss"], color="#e07b20", linewidth=2,
                       marker="s", markersize=8, linestyle="--", label="val")
    axes[1,2].set(title="Loss vs epoch", xlabel="Epoch", ylabel="Loss")
    axes[1,2].legend(); axes[1,2].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(cfg.checkpoint_dir, f"{log['experiment']}_curves.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {save_path}")
    plt.show()


def plot_train_vs_val(log, cfg: ModelConfig):
    """Single train-vs-validation loss plot, saved next to the checkpoints."""
    val_steps = log["steps"][cfg.eval_every // cfg.log_every - 1 :: cfg.eval_every // cfg.log_every]
    val_steps = val_steps[: len(log["val_loss"])]

    plt.figure(figsize=(10, 5))
    plt.plot(log["steps"], log["train_loss"], color="#2a78d6", linewidth=2, label="train")
    if val_steps:
        plt.plot(val_steps, log["val_loss"], color="#e07b20", linewidth=2,
                 marker="s", markersize=8, linestyle="--", label="val")
    plt.title(f"{log['experiment']} — train vs validation loss")
    plt.xlabel("Training step")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    save_path = os.path.join(cfg.checkpoint_dir, f"{log['experiment']}_train_val.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {save_path}")
    plt.show()
