"""Text generation with the KV cache: greedy or sampling with temperature, top-k, top-p and a repetition penalty."""
import time

import torch

DECODING = {
    'greedy': dict(greedy=True, repetition_penalty=1.0),
    'greedy + penalty': dict(greedy=True, repetition_penalty=1.2),
    'sampling': dict(temperature=0.8, top_k=50, top_p=0.9, repetition_penalty=1.1),
    'creative': dict(temperature=1.0, top_k=100, top_p=0.95, repetition_penalty=1.1),
}


def next_token(logits: torch.Tensor, seen: list, greedy=False, temperature=0.8, top_k=50, top_p=0.9, repetition_penalty=1.0,
               generator=None) -> int:
  """logits: (vocab,). Tokens already seen are made less likely: positive logits divided by the penalty, negative ones multiplied."""
  logits = logits.float().clone()
  if repetition_penalty != 1.0 and seen:
    index = torch.tensor(sorted(set(seen)), device=logits.device)
    values = logits[index]
    logits[index] = torch.where(values > 0, values / repetition_penalty, values * repetition_penalty)
  if greedy:
    return int(logits.argmax())
  logits = logits / max(temperature, 1e-5)
  if top_k:
    kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
    logits = logits.masked_fill(logits < kth, float('-inf'))
  probs, order = torch.sort(torch.softmax(logits, -1), descending=True)
  probs = probs.masked_fill(probs.cumsum(-1) - probs > top_p, 0.0)
  return int(order[torch.multinomial(probs / probs.sum(), 1, generator=generator)])


@torch.no_grad()
def generate_ids(model, prompt_ids: list, max_new_tokens=60, eos_id=None, generator=None, **decoding) -> list:
  """New token ids only. The prompt is read in one pass, then one token per step with the cache."""
  model.eval()
  model.reset_cache()
  device = next(model.parameters()).device
  max_new_tokens = min(max_new_tokens, model.config.max_position_embeddings - len(prompt_ids))
  logits, _ = model(torch.tensor([prompt_ids], device=device), start_pos=0, use_cache=True)
  out, position = [], len(prompt_ids)
  for _ in range(max_new_tokens):
    token = next_token(logits[0, -1], list(prompt_ids) + out, generator=generator, **decoding)
    if eos_id is not None and token == eos_id:
      break
    out.append(token)
    logits, _ = model(torch.tensor([[token]], device=device), start_pos=position, use_cache=True)
    position += 1
  model.reset_cache()
  return out


def generate(model, tokenizer, prompt: str, max_new_tokens=60, seed=None, **decoding):
  """(prompt + continuation as text, tokens per second)."""
  ids = tokenizer.encode(prompt, add_special_tokens=False)
  assert ids, 'empty prompt'
  generator = None
  if seed is not None:
    generator = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
  start = time.perf_counter()
  new = generate_ids(model, ids, max_new_tokens, tokenizer.eos_token_id, generator, **decoding)
  speed = len(new) / max(time.perf_counter() - start, 1e-9)
  return tokenizer.decode(ids + new, skip_special_tokens=True), speed
