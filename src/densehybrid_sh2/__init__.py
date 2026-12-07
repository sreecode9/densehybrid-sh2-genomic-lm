"""DenseHybridSH2 — a striped attention/Hyena genomic language model for phage DNA.

Written during a summer research internship at the School of AI & Data Engineering,
IIT Ropar, as a from-scratch study of the StripedHyena 2 architecture behind Evo 2.
"""

from .config import ModelConfig, ALL_CONFIGS, config_dev
from .tokenizer import dna_encode, dna_decode, VOCAB_SIZE_USED
from .data import FASTADataset, build_dataloaders
from .model import DenseHybridSH2, CompoundBlock
from .train import train, evaluate

__all__ = [
    "ModelConfig", "ALL_CONFIGS", "config_dev",
    "dna_encode", "dna_decode", "VOCAB_SIZE_USED",
    "FASTADataset", "build_dataloaders",
    "DenseHybridSH2", "CompoundBlock",
    "train", "evaluate",
]
