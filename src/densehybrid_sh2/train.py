"""Training loop: cosine schedule with warmup, gradient accumulation and evaluation."""

import os
import math
import time
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import ModelConfig
from .data import build_dataloaders
from .model import DenseHybridSH2

def cosine_lr_with_warmup(step: int, total_steps: int, warmup_steps: int, lr: float) -> float:
    if step < warmup_steps:
        return lr* step / max(1, warmup_steps)
    progress = (step - warmup_steps)/max(1, total_steps - warmup_steps)
    return lr* (0.1+0.9*0.5*(1.0 + math.cos(math.pi * progress)))

@torch.no_grad()
def evaluate(model: nn.Module, val_loader: DataLoader, device: torch.device, max_batches: int= 20):
    model.eval()
    total_loss, n = 0.0, 0
    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break
        x, y= x.to(device), y.to(device)
        logits= model(x)
        loss= F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        total_loss += loss.item()
        n += 1
    avg_loss = total_loss / max(n, 1)
    return avg_loss, math.exp(avg_loss)

def train(cfg: ModelConfig, fasta_dir: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype  = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    print(f"Device:{device}|dtype:{dtype}")

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)

    train_loader, val_loader, test_loader = build_dataloaders(cfg, fasta_dir)
    train_iter = iter(train_loader)

    model= DenseHybridSH2(cfg).to(device=device, dtype=dtype)

    decay_params= [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    no_decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    optim_groups = [
        {"params": decay_params,"weight_decay": cfg.weight_decay},
        {"params": no_decay_params,"weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(optim_groups, lr=cfg.learning_rate, betas=(0.9, 0.95))

    log = {
        "experiment": cfg.experiment_name,
        "train_loss":[],
        "val_loss":[],
        "val_ppl":[],
        "learning_rate":[],
        "grad_norm":[],
        "steps":[],
        "total_train_tokens": len(train_loader.dataset.tokens),
    }

    model.train()
    optimizer.zero_grad()
    t0 = time.time()

    for step in range(1, cfg.num_steps + 1):

        lr = cosine_lr_with_warmup(step, cfg.num_steps, cfg.warmup_steps, cfg.learning_rate)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        accum_loss = 0.0 # gradient accumulation
        for micro_step in range(cfg.grad_accum_steps):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y= next(train_iter)

            x, y= x.to(device), y.to(device)
            with torch.autocast(device_type=str(device).split(":")[0], dtype=dtype):
                logits = model(x)
                loss   = F.cross_entropy(
                    logits.view(-1, logits.size(-1)), y.view(-1)
                ) / cfg.grad_accum_steps

            loss.backward()
            accum_loss += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip) #optimiser step
        optimizer.step()
        optimizer.zero_grad()

        if step % cfg.log_every == 0: #logging
            elapsed = time.time() - t0
            tokens_per_sec = (
                cfg.batch_size * cfg.max_seq_len * cfg.grad_accum_steps * step
            ) / elapsed
            print(
                f"step {step:6d}/{cfg.num_steps}  "
                f"loss={accum_loss:.4f}  "
                f"ppl={math.exp(accum_loss):.1f}  "
                f"lr={lr:.2e}  "
                f"grad_norm={grad_norm:.3f}  "
                f"tok/s={tokens_per_sec:.0f}"
            )
            log["train_loss"].append(accum_loss)
            log["steps"].append(step)
            log["learning_rate"].append(lr)
            log["grad_norm"].append(float(grad_norm))

        if step % cfg.eval_every == 0: #validation
            val_loss, val_ppl = evaluate(model, val_loader, device)
            log["val_loss"].append(val_loss)
            log["val_ppl"].append(val_ppl)
            print(f"  ── VAL  loss={val_loss:.4f}  ppl={val_ppl:.1f}")
            model.train()

        if step % cfg.save_every == 0: #checkpoint
            ckpt_path = os.path.join(
                cfg.checkpoint_dir, f"{cfg.experiment_name}_step{step}.pt"
            )
            torch.save({
                "step":        step,
                "model_state": model.state_dict(),
                "optim_state": optimizer.state_dict(),
                "config":      cfg.__dict__,
                "log":         log,
            }, ckpt_path)
            print(f"  ── Checkpoint saved: {ckpt_path}")

    log_path = os.path.join(cfg.checkpoint_dir, f"{cfg.experiment_name}_log.json") #save final log
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"\nTraining complete. Log saved to {log_path}")
    print("\nRunning final evaluation on the test set")

    test_loss, test_ppl = evaluate(
       model,
       test_loader,
       device
    )

    print(f"Test Loss : {test_loss:.4f}")
    print(f"Test PPL  : {test_ppl:.2f}")

    log["test_loss"] = test_loss
    log["test_ppl"] = test_ppl
    return model, log
