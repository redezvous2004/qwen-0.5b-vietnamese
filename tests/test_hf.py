"""Our implementation and transformers.Qwen2ForCausalLM must give the same logits with the same weights, in both directions."""
import pytest
import torch

from qwen_vi.hf import from_hf_state_dict, to_hf_config, to_hf_model
from qwen_vi.model import Model

transformers = pytest.importorskip('transformers')


def test_weights_from_hugging_face_give_the_same_logits(tiny):
  hf = transformers.Qwen2ForCausalLM(to_hf_config(tiny)).eval()
  ours = Model(tiny).eval()
  ours.load_state_dict(from_hf_state_dict(hf.state_dict(), tiny))
  tokens = torch.randint(5, 100, (2, 20))
  with torch.no_grad():
    assert (hf(tokens).logits - ours(tokens)[0]).abs().max() < 1e-4


def test_export_to_hugging_face_gives_the_same_logits(tiny):
  ours = Model(tiny).eval()
  hf = to_hf_model(ours)
  tokens = torch.randint(5, 100, (2, 20))
  with torch.no_grad():
    assert (hf(tokens).logits - ours(tokens)[0]).abs().max() < 1e-4


def test_config_reads_rope_theta_from_either_layout():
  from qwen_vi.hf import config_from_hf
  base = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, vocab_size=100,
              intermediate_size=128, rms_norm_eps=1e-6, max_position_embeddings=4096)
  assert config_from_hf({**base, 'rope_theta': 1e6}).rope_theta == 1e6                                  # transformers 4
  assert config_from_hf({**base, 'rope_parameters': {'rope_theta': 1e6, 'rope_type': 'default'}}).rope_theta == 1e6  # transformers 5
