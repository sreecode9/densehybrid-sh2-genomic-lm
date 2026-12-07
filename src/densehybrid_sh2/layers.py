"""Building blocks: RMSNorm, SwiGLU MLP, the three Hyena operators and RoPE attention."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig

class RMSNorm(nn.Module):
   def __init__(self, hidden_size:int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.hidden_size = hidden_size
        self.scale = nn.Parameter(torch.ones(hidden_size))

   def forward(self, x:torch.Tensor)->torch.Tensor:
        norm = x.norm(2, dim=-1, keepdim=True)*(self.hidden_size ** -0.5)
        return self.scale*x/(norm + self.eps)

class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size:int, inner_size:int):
        super().__init__()
        self.l1 = nn.Linear(hidden_size, inner_size, bias=False)
        self.l2 = nn.Linear(hidden_size, inner_size, bias=False)
        self.l3 = nn.Linear(inner_size, hidden_size, bias=False)

    def forward(self, x:torch.Tensor)->torch.Tensor:
        return self.l3(F.silu(self.l1(x))*self.l2(x))

class ShortFIRFilter(nn.Module):
    def __init__(self, channels:int, kernel_size:int = 3):
        super().__init__()
        self.conv = nn.Conv1d(
            channels, channels,
            kernel_size=kernel_size,
            padding=kernel_size - 1,
            groups=channels,
            bias=True,
        )
        self.kernel_size = kernel_size

    def forward(self, x:torch.Tensor)->torch.Tensor:
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = x[:, :, :-(self.kernel_size - 1)]
        return x.transpose(1, 2)

class ImplicitMLPFilter(nn.Module):
    def __init__(self, filter_groups:int, hidden_dim:int = 64, num_freqs:int = 8):
        super().__init__()
        self.filter_groups = filter_groups
        self.register_buffer(
            'freqs',
            2*math.pi*torch.arange(1, num_freqs + 1).float()
        )
        in_dim = 2*num_freqs+1
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, filter_groups),
        )

    def forward(self, L:int, device:torch.device)->torch.Tensor:
        t=torch.arange(L, device=device).float()/L
        angles=t.unsqueeze(-1)*self.freqs.unsqueeze(0)
        feat=torch.cat(
            [t.unsqueeze(-1), torch.sin(angles), torch.cos(angles)], dim=-1
        )
        h = self.mlp(feat)
        return h.T

class HyenaCascade(nn.Module):
    def __init__(
        self,
        hidden_size:int,
        short_filter_length:int= 3,
        fir_inner_filter_length= None,
        hyena_filter_groups:int= None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.fir_inner_filter_length = fir_inner_filter_length
        self.hyena_filter_groups = hyena_filter_groups or hidden_size

        self.projections = nn.Linear(hidden_size, 3*hidden_size, bias=False)

        self.short_filter = ShortFIRFilter(3*hidden_size, kernel_size=short_filter_length)

        if fir_inner_filter_length is not None:
            self.h = nn.Parameter(
                torch.randn(self.hyena_filter_groups, 1, fir_inner_filter_length)
                *(fir_inner_filter_length**-0.5)
            )
            if fir_inner_filter_length>=128:
                self.D = nn.Parameter(torch.zeros(hidden_size))
            else:
                self.D = None
        else:
            self.h = None
            self.D = nn.Parameter(torch.zeros(hidden_size))
            self.implicit_filter = ImplicitMLPFilter(self.hyena_filter_groups)

        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def _fft_conv(self, signal: torch.Tensor,kernel: torch.Tensor)->torch.Tensor:
        B, D, L = signal.shape
        L_k = kernel.shape[-1]
        fft_len = L + L_k-1

        channels_per_group = D//self.hyena_filter_groups
        k_expanded = kernel.squeeze(1).repeat_interleave(channels_per_group, dim=0)

        k_padded = F.pad(k_expanded, (0, fft_len - L_k))
        S_f = torch.fft.rfft(signal.float(), n=fft_len, dim=-1)
        K_f = torch.fft.rfft(k_padded.float(), n=fft_len, dim=-1)

        Y_f = S_f*K_f.unsqueeze(0)
        y = torch.fft.irfft(Y_f, n=fft_len, dim=-1)[:, :, :L]
        return y.to(signal.dtype)

    def _apply_inner_filter(self, v: torch.Tensor, L: int)->torch.Tensor:
        v = v.transpose(1, 2)

        if self.h is not None:
            kernel = self.h.squeeze(1)
            y = self._fft_conv(v, kernel)
            if self.D is not None:
                y = y + v * self.D[None, :, None]
        else:
            kernel = self.implicit_filter(L, v.device)
            y = self._fft_conv(v, kernel)
            y = y + v*self.D[None, :, None]

        return y.transpose(1, 2)

    def forward(self, u: torch.Tensor)->torch.Tensor:
        B, L, D = u.shape

        z = self.projections(u) #4096->12288
        z = self.short_filter(z)

        x2, x1, v = z.chunk(3, dim=-1) #splits 12288 into three equal of 4096 along the last dimension
        gated = x1*v #inner gate: multiplies v element-wise with x1
        filtered = self._apply_inner_filter(gated, L) #applies the main filter (se,mr,li) to the gated signal
        y = filtered*x2 #multiplies filtered with outer gate x2

        return self.out_proj(y)

class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 1_000_000.0):
        super().__init__()
        inv_freq = 1.0/(base**(torch.arange(0, dim, 2).float()/dim))
        self.register_buffer('inv_freq', inv_freq)

    def forward(self, seq_len:int, device:torch.device):
        t = torch.arange(seq_len, device=device).float()
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos()[None, None], emb.sin()[None, None]


def _rotate_half(x:torch.Tensor)->torch.Tensor:
    half = x.shape[-1]//2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos:torch.Tensor, sin:torch.Tensor)->torch.Tensor:
    return x*cos+ _rotate_half(x)*sin

class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size:int, num_heads:int, rope_base:float = 1_000_000.0):
        super().__init__()
        assert hidden_size%num_heads == 0
        self.num_heads = num_heads #32 heads present
        self.head_dim = hidden_size//num_heads #4096/32=128

        self.Wqkv = nn.Linear(hidden_size, 3*hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, base=rope_base)

    def forward(self, x:torch.Tensor)->torch.Tensor:
        B, L, D = x.shape
        qkv = self.Wqkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        def reshape(t):
            return t.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        q, k, v = reshape(q), reshape(k), reshape(v)

        cos,sin = self.rope(L, x.device)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(attn_out)

def build_hyena_cascade(conv_type: str, cfg: ModelConfig) -> HyenaCascade:
    if conv_type == 'se':
        return HyenaCascade(
            hidden_size=cfg.hidden_size,
            short_filter_length=cfg.short_filter_length,
            fir_inner_filter_length=cfg.hcs_filter_length,   # 7
            hyena_filter_groups=cfg.hcs_filter_groups,        # 4096
        )
    elif conv_type == 'mr':
        return HyenaCascade(
            hidden_size=cfg.hidden_size,
            short_filter_length=cfg.short_filter_length,
            fir_inner_filter_length=cfg.hcm_filter_length,   # 128
            hyena_filter_groups=cfg.hcm_filter_groups,        # 512
        )
    elif conv_type == 'li':
        return HyenaCascade(
            hidden_size=cfg.hidden_size,
            short_filter_length=cfg.short_filter_length,
            fir_inner_filter_length=None,
            hyena_filter_groups=cfg.hcl_filter_groups,        # 4096
        )
    else:
        raise ValueError(f"conv_type must be 'se', 'mr', or 'li'. Got: {conv_type}")
