"""The DenseHybridSH2 model: compound blocks stacked into a causal DNA language model."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .layers import (
    RMSNorm, SwiGLUMLP, MultiHeadAttention, build_hyena_cascade,
)
from .tokenizer import dna_encode, dna_decode, BOS_ID, SEP_ID

CYCLE = ['se', 'mr', 'li']

class CompoundBlock(nn.Module):
   def __init__(self, block_idx: int, cfg: ModelConfig):
        super().__init__()

        conv_type = (
            cfg.fixed_conv_type if cfg.fixed_conv_type
            else CYCLE[block_idx % 3]
        )
        self.conv_type = conv_type
        self.norm1 = RMSNorm(cfg.hidden_size)   # before MHA
        self.norm2 = RMSNorm(cfg.hidden_size)   # before HyenaCascade
        self.norm3 = RMSNorm(cfg.hidden_size)   # before MLP

        # The three sub-layers
        self.attn  = MultiHeadAttention(cfg.hidden_size, cfg.num_attention_heads, cfg.rope_base)
        self.hyena = build_hyena_cascade(conv_type, cfg)
        self.mlp   = SwiGLUMLP(cfg.hidden_size, cfg.mlp_inner_size)

   def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attn(self.norm1(x))  + x   # attention sub-layer + residual
        x = self.hyena(self.norm2(x)) + x   # conv sub-layer + residual
        x = self.mlp(self.norm3(x))   + x   # MLP sub-layer + residual
        return x

class DenseHybridSH2(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg       = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.blocks    = nn.ModuleList([
            CompoundBlock(i, cfg)
            for i in range(cfg.num_compound_blocks)
        ])
        self.norm = RMSNorm(cfg.hidden_size)

        self._print_summary()

    def _print_summary(self):
        cfg = self.cfg
        print(f"\n{'='*60}")
        print(f"DenseHybridSH2  —  {cfg.experiment_name}")
        print(f"{'='*60}")
        print(f"hidden_size:{cfg.hidden_size}")
        print(f"num_attention_heads:{cfg.num_attention_heads}")
        print(f"head_dim:{cfg.hidden_size // cfg.num_attention_heads}")
        print(f"mlp_inner_size:{cfg.mlp_inner_size}")
        print(f"num_compound_blocks:{cfg.num_compound_blocks}")
        print(f"vocab_size:{cfg.vocab_size}")
        print(f"max_seq_len:{cfg.max_seq_len}")
        print(f"\nBlock layout:")
        for i, b in enumerate(self.blocks):
            print(f"Block {i:2d} : MHA + Hyena({b.conv_type.upper()}) + MLP")
        total = sum(p.numel() for p in self.parameters())
        print(f"\n  Total parameters: {total:,}  ({total/1e9:.3f}B)")
        print(f"{'='*60}\n")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)
        for block in self.blocks:
            x = block(x)                  # (B, L, hidden_size)
        x = self.norm(x)
        return x @ self.embedding.weight.T

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 200,
        temperature: float = 1.0,
        top_k:int   = 50,
        device:str   = "cpu",
    ) -> str:
        self.eval()
        ids = [BOS_ID] + dna_encode(prompt)
        ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

        for _ in range(max_new_tokens):
            ctx  = ids[:, -self.cfg.max_seq_len:]
            logits = self(ctx)[:, -1, :]

            logits = logits / max(temperature, 1e-6)

            if top_k > 0:
                topk_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < topk_vals[:, -1:]] = float("-inf")

            probs  = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            ids     = torch.cat([ids, next_id], dim=1)

            if next_id.item() == SEP_ID:
                break

        generated_ids = ids[0, 1:].tolist()
        return dna_decode(generated_ids)
