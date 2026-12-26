import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_vi.model import ModelConfig  # noqa: E402


@pytest.fixture
def tiny():
  torch.manual_seed(0)
  return ModelConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, vocab_size=100,
                     intermediate_size=128, max_position_embeddings=128, pad_token_id=1, eos_token_id=3)


class CharTokenizer:
  """One token per character, ids 5 and up, enough to test code that only calls encode and decode."""
  eos_token_id, pad_token_id, vocab_size = 3, 1, 100

  def encode(self, text, add_special_tokens=False):
    return [5 + (ord(c) % 90) for c in text]

  def decode(self, ids, skip_special_tokens=True):
    return ''.join(chr(i - 5 + 32) for i in ids if i >= 5)


@pytest.fixture
def char_tokenizer():
  return CharTokenizer()
