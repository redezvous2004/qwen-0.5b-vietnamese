"""Qwen2 architecture written in plain PyTorch.

    token ids -> embedding -> N x DecoderLayer -> RMSNorm -> lm_head -> logits
    DecoderLayer: h = x + Attention(RMSNorm(x)); out = h + MLP(RMSNorm(h))

Attention uses grouped-query attention (several query heads share one key/value head), rotary position embeddings in the
Qwen layout (first half of the head paired with the second half) and an optional KV cache for generation. The MLP is SwiGLU.
With the configuration of Qwen2.5-0.5B and its weights, the logits equal those of the Hugging Face implementation
(tests/test_hf.py checks it on a small random model).
"""
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.nn import functional as F

CHECKPOINT = 'qwen-0.5B.bin'


@dataclass
class ModelConfig:
  hidden_size: int = 1024
  num_hidden_layers: int = 24
  num_attention_heads: int = 16
  num_key_value_heads: Optional[int] = 4
  vocab_size: int = 32000
  intermediate_size: int = 5504
  rms_norm_eps: float = 1e-6
  rope_theta: float = 1000000.0
  max_position_embeddings: int = 4096
  tie_word_embeddings: bool = True
  max_batch_size: int = 4
  dropout: float = 0.0
  use_flash_attention: bool = True
  device: Optional[str] = None
  bos_token_id: Optional[int] = None
  eos_token_id: Optional[int] = None
  pad_token_id: Optional[int] = None

  @property
  def head_dim(self) -> int:
    return self.hidden_size // self.num_attention_heads

  def save(self, path):
    Path(path).write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding='utf-8')

  @classmethod
  def load(cls, path) -> 'ModelConfig':
    values = json.loads(Path(path).read_text(encoding='utf-8'))
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in values.items() if k in known})


def precompute_theta_pos_frequencies(head_dim: int, seq_len: int, theta: float = 10000.0):
  """cos and sin tables of shape (seq_len, head_dim), each angle written in both halves (Qwen layout)."""
  assert head_dim % 2 == 0, 'head_dim must be even'
  inv_freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
  freqs = torch.outer(torch.arange(seq_len).float(), inv_freqs)
  emb = torch.cat((freqs, freqs), dim=-1)
  return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
  x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
  return torch.cat((-x2, x1), dim=-1)


def apply_rotary_embeddings(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
  """x: (batch, seq_len, heads, head_dim); cos, sin: (seq_len, head_dim)."""
  cos = cos.unsqueeze(0).unsqueeze(2).to(dtype=x.dtype)
  sin = sin.unsqueeze(0).unsqueeze(2).to(dtype=x.dtype)
  return x * cos + rotate_half(x) * sin


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
  """(b, s, n_kv, d) -> (b, s, n_kv * n_rep, d): every key/value head is repeated for the query heads of its group."""
  if n_rep == 1:
    return x
  batch, seq_len, n_kv_heads, head_dim = x.shape
  return x.unsqueeze(3).expand(batch, seq_len, n_kv_heads, n_rep, head_dim).reshape(batch, seq_len, n_kv_heads * n_rep, head_dim)


class RMSNorm(nn.Module):
  """x / sqrt(mean(x^2) + eps) * weight, computed in float32. No mean subtraction and no bias, unlike LayerNorm."""

  def __init__(self, dim: int, eps: float = 1e-6):
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(dim))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    dtype = x.dtype
    x = x.to(torch.float32)
    return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)).to(dtype) * self.weight


class Attention(nn.Module):
  """Grouped-query attention with RoPE and a preallocated KV cache. q, k, v projections have a bias, the output one has not (as in Qwen2)."""

  def __init__(self, config: ModelConfig):
    super().__init__()
    self.config = config
    self.n_heads = config.num_attention_heads
    self.n_kv_heads = config.num_key_value_heads or config.num_attention_heads
    assert self.n_heads % self.n_kv_heads == 0, 'num_attention_heads must be a multiple of num_key_value_heads'
    self.head_dim = config.hidden_size // self.n_heads
    self.n_rep = self.n_heads // self.n_kv_heads

    self.q_proj = nn.Linear(config.hidden_size, self.n_heads * self.head_dim, bias=True)
    self.k_proj = nn.Linear(config.hidden_size, self.n_kv_heads * self.head_dim, bias=True)
    self.v_proj = nn.Linear(config.hidden_size, self.n_kv_heads * self.head_dim, bias=True)
    self.output_proj = nn.Linear(self.n_heads * self.head_dim, config.hidden_size, bias=False)

    self.use_flash = config.use_flash_attention
    self.dropout = config.dropout
    self.cache_k = self.cache_v = None

  def reset_cache(self):
    self.cache_k = self.cache_v = None

  def forward(self, x, cos, sin, start_pos: int = 0, use_cache: bool = False):
    batch_size, seq_len, _ = x.shape
    q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim)
    k = self.k_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
    v = self.v_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
    q = apply_rotary_embeddings(q, cos, sin)
    k = apply_rotary_embeddings(k, cos, sin)

    if use_cache:
      if self.cache_k is None or self.cache_k.size(0) < batch_size:
        shape = (batch_size, self.config.max_position_embeddings, self.n_kv_heads, self.head_dim)
        self.cache_k = torch.zeros(shape, device=x.device, dtype=x.dtype)
        self.cache_v = torch.zeros(shape, device=x.device, dtype=x.dtype)
      self.cache_k[:batch_size, start_pos: start_pos + seq_len] = k
      self.cache_v[:batch_size, start_pos: start_pos + seq_len] = v
      keys = self.cache_k[:batch_size, : start_pos + seq_len]
      values = self.cache_v[:batch_size, : start_pos + seq_len]
    else:
      keys, values = k, v

    q = q.transpose(1, 2)
    keys = repeat_kv(keys, self.n_rep).transpose(1, 2)
    values = repeat_kv(values, self.n_rep).transpose(1, 2)
    k_len = keys.size(2)
    dropout = self.dropout if self.training else 0.0

    # is_causal=True aligns the mask on the top-left corner, which is wrong when the queries are the last tokens of a longer
    # cached sequence: then the mask is built aligned on the bottom-right corner.
    future = torch.triu(torch.ones(seq_len, k_len, device=x.device, dtype=torch.bool), diagonal=k_len - seq_len + 1)
    if self.use_flash:
      if seq_len == k_len:
        out = F.scaled_dot_product_attention(q, keys, values, dropout_p=dropout, is_causal=True)
      else:
        out = F.scaled_dot_product_attention(q, keys, values, attn_mask=~future, dropout_p=dropout)
    else:
      scores = (q @ keys.transpose(-2, -1)) / math.sqrt(self.head_dim)
      scores = F.softmax(scores.masked_fill(future, float('-inf')).float(), dim=-1).to(q.dtype)
      out = F.dropout(scores, p=dropout, training=self.training) @ values

    out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.n_heads * self.head_dim)
    return self.output_proj(out)


class MLP(nn.Module):
  """SwiGLU: down(silu(gate(x)) * up(x)). The SiLU branch decides how much of the up branch goes through."""

  def __init__(self, config: ModelConfig):
    super().__init__()
    self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
    self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
    self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

  def forward(self, x):
    return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
  def __init__(self, config: ModelConfig):
    super().__init__()
    self.self_attn = Attention(config)
    self.mlp = MLP(config)
    self.input_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    self.post_attention_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

  def forward(self, x, cos, sin, start_pos: int = 0, use_cache: bool = False):
    h = x + self.self_attn(self.input_norm(x), cos, sin, start_pos=start_pos, use_cache=use_cache)
    return h + self.mlp(self.post_attention_norm(h))


class Model(nn.Module):
  def __init__(self, config: ModelConfig):
    super().__init__()
    self.config = config
    self.embed_token = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
    self.layers = nn.ModuleList([DecoderLayer(config) for _ in range(config.num_hidden_layers)])
    self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    self.apply(self._init_weights)
    if config.tie_word_embeddings:
      self.lm_head.weight = self.embed_token.weight
    cos, sin = precompute_theta_pos_frequencies(config.head_dim, config.max_position_embeddings, theta=config.rope_theta)
    self.register_buffer('rope_cos', cos, persistent=False)
    self.register_buffer('rope_sin', sin, persistent=False)

  @staticmethod
  def _init_weights(module):
    if isinstance(module, nn.Linear):
      nn.init.normal_(module.weight, mean=0.0, std=0.02)
      if module.bias is not None:
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
      nn.init.normal_(module.weight, mean=0.0, std=0.02)

  def reset_cache(self):
    for layer in self.layers:
      layer.self_attn.reset_cache()

  def hidden_states(self, tokens: torch.Tensor, start_pos: int = 0, use_cache: bool = False) -> torch.Tensor:
    """Output of the final RMSNorm, (batch, seq_len, hidden_size): what lm_head reads, and what a classifier can read."""
    seq_len = tokens.shape[1]
    h = self.embed_token(tokens)
    cos = self.rope_cos[start_pos: start_pos + seq_len]
    sin = self.rope_sin[start_pos: start_pos + seq_len]
    for layer in self.layers:
      h = layer(h, cos, sin, start_pos=start_pos, use_cache=use_cache)
    return self.norm(h)

  def forward(self, tokens, labels=None, start_pos: int = 0, use_cache: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Logits, and when labels are given the next-token cross-entropy (labels -100 are ignored)."""
    logits = self.lm_head(self.hidden_states(tokens, start_pos, use_cache))
    loss = None
    if labels is not None:
      loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
    return logits, loss


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
  """Shared tensors (tied embedding) are counted once."""
  return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def save_checkpoint(model: Model, out_dir):
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  torch.save(model.state_dict(), out_dir / CHECKPOINT)
  model.config.save(out_dir / 'config.json')


def load_checkpoint(out_dir, device='cpu', dtype=None) -> Model:
  """Folder with config.json and qwen-0.5B.bin, as written by save_checkpoint and by the training notebook."""
  out_dir = Path(out_dir)
  model = Model(ModelConfig.load(out_dir / 'config.json'))
  model.load_state_dict(torch.load(out_dir / CHECKPOINT, map_location='cpu', weights_only=True, mmap=True))
  return model.to(device=device, dtype=dtype).eval()
