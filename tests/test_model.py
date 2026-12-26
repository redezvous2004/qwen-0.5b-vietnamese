import copy

import torch

from qwen_vi.generate import generate_ids, next_token
from qwen_vi.model import (MLP, Attention, DecoderLayer, Model, ModelConfig, RMSNorm, count_params, load_checkpoint,
                           precompute_theta_pos_frequencies, save_checkpoint)


def test_rmsnorm_gives_unit_rms_and_ignores_scale():
  norm = RMSNorm(64)
  x = torch.randn(2, 5, 64) * 7.0
  y = norm(x)
  assert torch.allclose(y.pow(2).mean(-1).sqrt(), torch.ones(2, 5), atol=1e-3)
  assert torch.allclose(norm(x * 100), y, atol=1e-3)
  assert torch.isfinite(RMSNorm(64).half()(torch.full((1, 1, 64), 300.0, dtype=torch.float16))).all()


def test_attention_is_causal_and_both_paths_agree(tiny):
  attention = Attention(tiny).eval()
  cos, sin = precompute_theta_pos_frequencies(tiny.head_dim, 10, tiny.rope_theta)
  x = torch.randn(2, 10, 64)
  out = attention(x, cos, sin)
  changed = x.clone()
  changed[:, -1] = torch.randn(2, 64)
  assert (attention(changed, cos, sin)[:, :-1] - out[:, :-1]).abs().max() < 1e-5  # the future does not leak
  changed = x.clone()
  changed[:, 0] = torch.randn(2, 64)
  assert (attention(changed, cos, sin)[:, 1:] - out[:, 1:]).abs().max() > 1e-4  # the past is used
  attention.use_flash = False
  assert (attention(x, cos, sin) - out).abs().max() < 1e-5


def test_kv_cache_matches_full_forward(tiny):
  attention = Attention(tiny).eval()
  cos, sin = precompute_theta_pos_frequencies(tiny.head_dim, 10, tiny.rope_theta)
  x = torch.randn(2, 10, 64)
  for flash in (True, False):
    attention.use_flash = flash
    attention.reset_cache()
    full = attention(x, cos, sin)
    attention.reset_cache()
    steps = [attention(x[:, t: t + 1], cos[t: t + 1], sin[t: t + 1], start_pos=t, use_cache=True) for t in range(10)]
    assert (torch.cat(steps, 1) - full).abs().max() < 1e-4
    attention.reset_cache()
    prefix = attention(x[:, :6], cos[:6], sin[:6], start_pos=0, use_cache=True)
    rest = attention(x[:, 6:], cos[6:], sin[6:], start_pos=6, use_cache=True)  # several new tokens at once
    assert (torch.cat([prefix, rest], 1) - full).abs().max() < 1e-4


def test_mlp_has_no_bias_and_gate_zero_gives_zero(tiny):
  mlp = MLP(tiny)
  assert count_params(mlp) == 3 * tiny.hidden_size * tiny.intermediate_size
  with torch.no_grad():
    mlp.gate_proj.weight.zero_()
  assert mlp(torch.randn(2, 5, 64)).abs().max() < 1e-6


def test_decoder_layer_residual(tiny):
  layer = DecoderLayer(tiny).eval()
  cos, sin = precompute_theta_pos_frequencies(tiny.head_dim, 6, tiny.rope_theta)
  x = torch.randn(2, 6, 64, requires_grad=True)
  probe = copy.deepcopy(layer)
  with torch.no_grad():
    probe.self_attn.output_proj.weight.zero_()
    probe.mlp.down_proj.weight.zero_()
  assert torch.allclose(probe(x, cos, sin), x, atol=1e-6)
  layer(x, cos, sin).sum().backward()
  assert x.grad.abs().sum() > 0


def test_model_loss_ties_and_size(tiny):
  model = Model(tiny)
  assert model.lm_head.weight is model.embed_token.weight
  tokens = torch.randint(5, 100, (2, 12))
  logits, loss = model(tokens, labels=tokens)
  assert logits.shape == (2, 12, 100)
  assert abs(loss.item() - torch.log(torch.tensor(100.0)).item()) < 0.5  # untrained: close to a uniform guess
  c = ModelConfig()  # parameter count of the real configuration, without allocating 2 GB
  per_layer = (c.hidden_size * (c.hidden_size + 2 * c.num_key_value_heads * c.head_dim) + c.hidden_size + 2 * c.num_key_value_heads * c.head_dim
               + c.hidden_size * c.hidden_size + 3 * c.hidden_size * c.intermediate_size + 2 * c.hidden_size)
  assert c.vocab_size * c.hidden_size + c.num_hidden_layers * per_layer + c.hidden_size == 501_568_512


def test_overfits_one_batch(tiny):
  model = Model(tiny)
  tokens = torch.randint(5, 100, (4, 16))
  optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
  for _ in range(150):
    _, loss = model(tokens, labels=tokens)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
  assert loss.item() < 0.1


def test_generation_with_cache_equals_without(tiny):
  model = Model(tiny).eval()
  prompt = [5, 6, 7, 8]
  cached = generate_ids(model, prompt, 10, greedy=True)
  ids = list(prompt)
  with torch.no_grad():
    for _ in range(10):
      ids.append(int(model(torch.tensor([ids]))[0][0, -1].argmax()))
  assert cached == ids[len(prompt):]


def test_next_token_penalty_and_top_k():
  logits = torch.tensor([1.0, 3.0, 2.9, -1.0])
  assert next_token(logits, [], greedy=True) == 1
  assert next_token(logits, [1], greedy=True, repetition_penalty=2.0) == 2
  draws = {next_token(logits, [], temperature=1.0, top_k=2, top_p=1.0, generator=torch.Generator().manual_seed(s)) for s in range(50)}
  assert draws == {1, 2}


def test_checkpoint_round_trip(tiny, tmp_path):
  model = Model(tiny)
  save_checkpoint(model, tmp_path)
  loaded = load_checkpoint(tmp_path)
  tokens = torch.randint(5, 100, (1, 8))
  assert torch.equal(model.eval()(tokens)[0], loaded(tokens)[0])
