"""FASTA data pipeline: parsing, fixed-length windowing and dataloaders."""

import os
import glob
import random
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader

from .config import ModelConfig
from .tokenizer import (
    dna_encode, CLS_ID, SEP_ID, BOS_ID, PAD_ID,
)

class FASTADataset(Dataset):
    def __init__(
    self,
    fasta_dir: str,
    seq_len: int = 8192,
    split: str = "train",
    train_frac: float = 0.80,
    val_frac: float = 0.10,
    test_frac: float = 0.10,
    seed: int = 42,
    ):
        super().__init__()
        self.seq_len = seq_len

        patterns = ["*.fasta", "*.fa", "*.fna", "*.ffn", "*.faa"]
        files = []
        for pat in patterns:
            files.extend(glob.glob(os.path.join(fasta_dir, "**", pat), recursive=True))
        files = sorted(set(files))
        if len(files) == 0:
            raise FileNotFoundError(
                f"No FASTA files found under {fasta_dir}. "
                "Expected extensions: .fasta / .fa / .fna / .ffn / .faa"
            )
        rng = random.Random(seed)
        rng.shuffle(files)

        n_total = len(files)
        n_train = int(train_frac * n_total)
        n_val = int(val_frac * n_total)

        train_files = files[:n_train]
        val_files = files[n_train:n_train + n_val]
        test_files = files[n_train + n_val:]

        if split == "train":
            files = train_files
        elif split == "val":
            files = val_files
        elif split == "test":
            files = test_files
        else:
            raise ValueError("split must be 'train', 'val', or 'test'")

        print(f"[FASTADataset] {split}: {len(files)} files found in {fasta_dir}")

        tokens = []
        n_seq  = 0
        for path in files:
            for header, seq in self._parse_fasta(path):
                if len(seq) < 10:
                    continue
                tokens.append(BOS_ID)
                tokens.extend(dna_encode(seq))
                tokens.append(SEP_ID)
                n_seq += 1

        self.tokens = torch.tensor(tokens, dtype=torch.long)
        print(
            f"[FASTADataset] {split}: {n_seq} sequences, "
            f"{len(self.tokens):,} tokens total "
            f"({len(self.tokens)/1e6:.1f}M nt)"
        )

        self._n_windows = max(1, len(self.tokens) - self.seq_len - 1)

    @staticmethod
    def _parse_fasta(path: str):
        header, seq_parts = None, []
        try:
            with open(path, "r", errors="replace") as fh:
                for line in fh:
                    line = line.rstrip()
                    if line.startswith(">"):
                        if header is not None:
                            yield header, "".join(seq_parts)
                        header    = line[1:]
                        seq_parts = []
                    elif line:
                        seq_parts.append(line)
                if header is not None:
                    yield header, "".join(seq_parts)
        except Exception as e:
            print(f"  Warning: could not read {path}: {e}")

    def __len__(self) -> int:
        return self._n_windows

    def __getitem__(self, idx: int):
        start = random.randint(0, len(self.tokens) - self.seq_len - 1)
        x = self.tokens[start : start + self.seq_len]
        y = self.tokens[start + 1 : start + self.seq_len + 1]
        return x, y


def build_dataloaders(cfg: ModelConfig, fasta_dir: str):

    train_ds = FASTADataset(
        fasta_dir,
        seq_len=cfg.max_seq_len,
        split="train"
    )

    val_ds = FASTADataset(
        fasta_dir,
        seq_len=cfg.max_seq_len,
        split="val"
    )

    test_ds = FASTADataset(
        fasta_dir,
        seq_len=cfg.max_seq_len,
        split="test"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )

    return train_loader, val_loader, test_loader
