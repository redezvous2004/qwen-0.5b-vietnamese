"""Conversion between this implementation and Hugging Face Qwen2 (transformers.Qwen2ForCausalLM).

Only the names differ: embed_tokens -> embed_token, o_proj -> output_proj, input_layernorm -> input_norm,
post_attention_layernorm -> post_attention_norm, and the "model." prefix.
"""
from .model import Model, ModelConfig

LAYER_NAMES = {
    'self_attn.o_proj': 'self_attn.output_proj',
    'input_layernorm': 'input_norm',
    'post_attention_layernorm': 'post_attention_norm',
}


def _rope_theta(hf_config: dict) -> float:
  """transformers 4 writes rope_theta at the top of config.json, transformers 5 inside rope_parameters."""
  if 'rope_theta' in hf_config:
    return hf_config['rope_theta']
  return (hf_config.get('rope_parameters') or {}).get('rope_theta', 10000.0)


def config_from_hf(hf_config: dict, max_position_embeddings: int = 2048) -> ModelConfig:
  """ModelConfig for a Hugging Face Qwen2 config.json. The context is capped because the KV cache is allocated for its whole length."""
  return ModelConfig(
      hidden_size=hf_config['hidden_size'], num_hidden_layers=hf_config['num_hidden_layers'],
      num_attention_heads=hf_config['num_attention_heads'], num_key_value_heads=hf_config['num_key_value_heads'],
      vocab_size=hf_config['vocab_size'], intermediate_size=hf_config['intermediate_size'],
      rms_norm_eps=hf_config['rms_norm_eps'], rope_theta=_rope_theta(hf_config),
      max_position_embeddings=min(max_position_embeddings, hf_config.get('max_position_embeddings', max_position_embeddings)),
      tie_word_embeddings=hf_config.get('tie_word_embeddings', True),
      bos_token_id=hf_config.get('bos_token_id'), eos_token_id=hf_config.get('eos_token_id'))


def from_hf_state_dict(hf_sd: dict, config: ModelConfig) -> dict:
  out = {'embed_token.weight': hf_sd['model.embed_tokens.weight'], 'norm.weight': hf_sd['model.norm.weight'],
         'lm_head.weight': hf_sd.get('lm_head.weight', hf_sd['model.embed_tokens.weight'])}
  for i in range(config.num_hidden_layers):
    prefix = f'model.layers.{i}.'
    for name, value in hf_sd.items():
      if name.startswith(prefix):
        rest = name[len(prefix):]
        for hf_name, my_name in LAYER_NAMES.items():
          if rest.startswith(hf_name + '.'):
            rest = my_name + rest[len(hf_name):]
        out[f'layers.{i}.{rest}'] = value
  return out


def to_hf_state_dict(sd: dict, config: ModelConfig) -> dict:
  out = {'model.embed_tokens.weight': sd['embed_token.weight'], 'model.norm.weight': sd['norm.weight']}
  if not config.tie_word_embeddings:
    out['lm_head.weight'] = sd['lm_head.weight']
  for name, value in sd.items():
    if name.startswith('layers.'):
      _, i, rest = name.split('.', 2)
      for hf_name, my_name in LAYER_NAMES.items():
        if rest.startswith(my_name + '.'):
          rest = hf_name + rest[len(my_name):]
      out[f'model.layers.{i}.{rest}'] = value
  return out


def to_hf_config(config: ModelConfig):
  from transformers import Qwen2Config
  return Qwen2Config(
      vocab_size=config.vocab_size, hidden_size=config.hidden_size, intermediate_size=config.intermediate_size,
      num_hidden_layers=config.num_hidden_layers, num_attention_heads=config.num_attention_heads,
      num_key_value_heads=config.num_key_value_heads, max_position_embeddings=config.max_position_embeddings,
      rms_norm_eps=config.rms_norm_eps, rope_theta=config.rope_theta, tie_word_embeddings=config.tie_word_embeddings,
      bos_token_id=config.bos_token_id, eos_token_id=config.eos_token_id, pad_token_id=config.pad_token_id,
      attention_dropout=0.0, use_sliding_window=False)


def to_hf_model(model: Model):
  """transformers.Qwen2ForCausalLM with the same weights, to save with save_pretrained or push to the Hub."""
  from transformers import Qwen2ForCausalLM
  hf = Qwen2ForCausalLM(to_hf_config(model.config))
  missing, unexpected = hf.load_state_dict(to_hf_state_dict(model.state_dict(), model.config), strict=False)
  missing = [m for m in missing if not (m == 'lm_head.weight' and model.config.tie_word_embeddings)]
  assert not missing and not unexpected, (missing, unexpected)
  return hf.eval()


def load_hf(repo: str = 'Qwen/Qwen2.5-0.5B', max_position_embeddings: int = 2048, device='cpu', dtype=None) -> Model:
  """A Qwen2 model of the Hub (for example Qwen/Qwen2.5-0.5B) loaded into this implementation."""
  from huggingface_hub import hf_hub_download
  from safetensors.torch import load_file
  config = hub_config(repo, max_position_embeddings)
  model = Model(config)
  model.load_state_dict(from_hf_state_dict(load_file(hf_hub_download(repo, 'model.safetensors')), config))
  return model.to(device=device, dtype=dtype).eval()


def hub_config(repo: str, max_position_embeddings: int = 2048) -> ModelConfig:
  import json

  from huggingface_hub import hf_hub_download
  with open(hf_hub_download(repo, 'config.json'), encoding='utf-8') as f:
    return config_from_hf(json.load(f), max_position_embeddings)


def load_model(source, device='cpu', dtype=None) -> Model:
  """A checkpoint folder (config.json + qwen-0.5B.bin) or a Qwen2 repository of the Hub, for example KienCAS/qwen-0.5b-vi-base."""
  from pathlib import Path

  from .model import load_checkpoint
  if Path(source).is_dir():
    return load_checkpoint(source, device, dtype)
  return load_hf(str(source), device=device, dtype=dtype)
