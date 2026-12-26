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
